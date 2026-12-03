"""Thin application adapter around the existing pipelines and experiment settings."""

from collections import OrderedDict
from threading import BoundedSemaphore

import httpx
from prometheus_client import Counter

from raglab.config import ChunkingConfig, EmbeddingConfig, RagLabConfig
from raglab.embeddings.providers import PROFILES
from raglab.experiments.comparison import Experiment, _resolved
from raglab.generation.models import GENERATION_MODELS
from raglab.pipelines.registry import PIPELINES, create_pipeline
from raglab.utilities.ollama import OllamaClient, OllamaError, run_budget
from raglab_app.catalog import DataCatalog, read_object
from raglab_app.contracts import (
    Answer,
    Evidence,
    PipelineRequest,
    Provenance,
    Registry,
    RegistryItem,
    Result,
)
from raglab_app.settings import Settings, local_path

CACHE_EVENTS = Counter(
    "raglab_cache_events_total",
    "Observed application cache and index events",
    ["result"],
)
INFERENCE_FAILURES = Counter(
    "raglab_inference_failures_total", "Local inference or job failures", ["operation"]
)


class Busy(RuntimeError):
    """The bounded inference slot is occupied."""


class Engine:
    def __init__(self, settings: Settings):
        self.settings = settings
        self.catalog = DataCatalog(settings)
        self.slot = BoundedSemaphore(1)
        self.pool = OrderedDict()

    def files(self, model: str):
        root = local_path(self.settings.root, f"models/{model}")
        return local_path(root, "model.onnx"), local_path(root, "tokenizer.json")

    def base(self, timeout: float = 60):
        model, tokenizer = self.files("ms-marco-MiniLM-L6-v2")
        return RagLabConfig.model_validate(
            {
                "ollama": {
                    "endpoint": self.settings.ollama,
                    "connect_timeout_seconds": 3,
                    "timeout_seconds": timeout,
                },
                "pipeline": {
                    "timeout_seconds": timeout,
                    "cross_encoder_model": model,
                    "cross_encoder_tokenizer": tokenizer,
                    "max_hops": 2,
                    "max_llm_calls": 5,
                },
                "dense": {
                    "cache_dir": self.settings.cache,
                    "generation": {"context_window": 8192},
                },
            }
        )

    def spec(self, config: PipelineRequest, identifier: str):
        embedding = config.embedding
        profile = PROFILES[embedding]
        options = {"model": embedding}
        if not profile.ollama_tag:
            model, tokenizer = self.files(embedding)
            options |= {"onnx_model": model, "tokenizer": tokenizer}
        return Experiment(
            id=identifier,
            architecture=config.architecture,
            embedding=EmbeddingConfig.model_validate(options),
            generation=config.generation,
            chunking=ChunkingConfig(
                strategy=config.chunking,
                size=config.size,
                overlap=config.overlap,
                parent_size=max(1800, config.size + 400),
            ),
            top_k=config.top_k,
            candidates=config.candidates,
        )

    def inventory(self):
        try:
            with httpx.Client(
                base_url=self.settings.ollama, timeout=2.0, trust_env=False
            ) as client:
                response = client.get("/api/tags")
                response.raise_for_status()
                return {row["name"]: row for row in response.json()["models"]}
        except (httpx.HTTPError, KeyError, ValueError, TypeError):
            return None

    def registry(self) -> Registry:
        inventory = self.inventory()
        embeddings = []
        for name, profile in PROFILES.items():
            if profile.ollama_tag:
                row = (
                    inventory.get(profile.ollama_tag) if inventory is not None else None
                )
                usable = bool(row) if inventory is not None else None
                digest = row.get("digest") if row else None
            else:
                try:
                    model, tokenizer = self.files(name)
                    usable = model.is_file() and tokenizer.is_file()
                    manifest = local_path(model.parent, "manifest.json")
                    digest = (
                        read_object(manifest).get("revision")
                        if usable and manifest.is_file()
                        else None
                    )
                except (ValueError, OSError):
                    usable, digest = False, None
            embeddings.append(
                RegistryItem(
                    id=name,
                    label=name,
                    available=usable,
                    revision=digest,
                    backend="Ollama" if profile.ollama_tag else "CPU ONNX",
                )
            )
        generators = []
        for name, tag in GENERATION_MODELS.items():
            row = inventory.get(tag) if inventory is not None else None
            generators.append(
                RegistryItem(
                    id=name,
                    label=tag,
                    available=bool(row) if inventory is not None else None,
                    revision=row.get("digest") if row else None,
                    backend="Ollama",
                )
            )
        model, tokenizer = self.files("ms-marco-MiniLM-L6-v2")
        return Registry(
            architectures=[
                RegistryItem(
                    id=name,
                    label=label,
                    available=(model.is_file() and tokenizer.is_file())
                    if name == "hybrid-rerank"
                    else True,
                )
                for name, label in PIPELINES.items()
            ],
            embeddings=embeddings,
            generators=generators,
            chunking=["fixed", "recursive", "semantic", "parent_child"],
        )

    def _answer(
        self, question, corpus, paths, config, identifier, base, client, installed
    ):
        config, models, identity = _resolved(
            base, self.spec(config, identifier), installed, client
        )
        with OllamaClient(config.ollama) as runtime:
            pipeline = create_pipeline(runtime, config, index_pool=self.pool)
            pipeline.index_documents(paths)
            for event in pipeline.index_execution.events:
                if "cache_hit" in event:
                    CACHE_EVENTS.labels("hit" if event["cache_hit"] else "miss").inc()
            answer, retrieved, timings = pipeline.query_with_timings(question)
        sources = self.catalog.sources(corpus)
        items = []
        for row in retrieved:
            chunk = row.chunk
            metadata = chunk.metadata
            from pathlib import Path

            filename = Path(str(metadata.get("filename", chunk.document_id))).name
            source = (
                sources.get(chunk.document_id)
                or sources.get(filename)
                or {"title": filename, "source": filename}
            )
            items.append(
                Evidence(
                    id=chunk.id,
                    document_id=chunk.document_id,
                    rank=row.rank,
                    score=row.score,
                    text=str(metadata.get("parent_text", chunk.text)),
                    cited=chunk.id in answer.cited_chunk_ids,
                    provenance=Provenance(
                        title=source["title"],
                        url=source.get("url"),
                        source=source.get("source"),
                        start=metadata.get("start_char"),
                        end=metadata.get("end_char"),
                        parent_start=metadata.get("parent_start_char"),
                        parent_end=metadata.get("parent_end_char"),
                    ),
                )
            )
        trace = pipeline.execution.model_dump(mode="json", exclude={"settings"})
        traces = [
            {
                key: value
                for key, value in event.items()
                if key not in {"query", "argument"}
            }
            for event in trace["events"]
        ]
        trace["events"] = traces
        trace["index_events"] = pipeline.index_execution.events
        return Answer(
            architecture=pipeline.configuration_id,
            answer=answer.text,
            evidence=items,
            timings=timings.model_dump(mode="json"),
            execution=trace,
            models=models,
            fingerprint=identity,
        )

    def query(self, request):
        if not self.slot.acquire(blocking=False):
            raise Busy("The inference slot is busy")
        try:
            with run_budget(request.settings.timeout_seconds, 6):
                paths = self.catalog.retrieval_paths(request.corpus)
                base = self.base(request.settings.timeout_seconds)
                with OllamaClient(base.ollama) as client:
                    installed = client.installed_models()
                    return self._answer(
                        request.question,
                        request.corpus,
                        paths,
                        request.settings,
                        "query",
                        base,
                        client,
                        installed,
                    )
        finally:
            self.slot.release()

    def compare(self, request):
        if not self.slot.acquire(blocking=False):
            raise Busy("The inference slot is busy")
        try:
            with run_budget(
                min(request.settings.timeout_seconds * len(request.architectures), 180),
                24,
            ):
                paths = self.catalog.retrieval_paths(request.corpus)
                base = self.base(request.settings.timeout_seconds)
                rows = []
                with OllamaClient(base.ollama) as client:
                    installed = client.installed_models()
                    for architecture in request.architectures:
                        config = request.settings.model_copy(
                            update={"architecture": architecture}
                        )
                        try:
                            answer = self._answer(
                                request.question,
                                request.corpus,
                                paths,
                                config,
                                architecture,
                                base,
                                client,
                                installed,
                            )
                            rows.append(
                                Result(architecture=architecture, result=answer)
                            )
                        except (OllamaError, ValueError, RuntimeError, OSError):
                            INFERENCE_FAILURES.labels("comparison").inc()
                            rows.append(
                                Result(
                                    architecture=architecture,
                                    error="This configuration could not complete within the local limits.",
                                )
                            )
                return rows
        finally:
            self.slot.release()
