"""Verified local Ollama revisions for comparison runs."""

from raglab.utilities.ollama import OllamaClient

GENERATION_MODELS = {
    "qwen": "qwen3.5:9b",
    "llama3.1": "llama3.1:8b",
    "gemma3": "gemma3:4b",
}


def model_revision(client: OllamaClient, tag: str, installed: dict[str, dict]) -> dict:
    canonical = tag if ":" in tag.rsplit("/", 1)[-1] else f"{tag}:latest"
    entry = installed.get(canonical)
    if not entry or not entry.get("digest"):
        raise ValueError(f"Local Ollama tag unavailable: {canonical}")
    show = client.show_model(canonical)
    info = show.get("model_info", {})
    context_key = f"{info.get('general.architecture')}.context_length"
    details = show.get("details") or entry.get("details", {})
    return {
        "tag": canonical,
        "digest": entry["digest"],
        "quantization": details.get("quantization_level"),
        "context_length": info.get(context_key),
        "parameter_size": details.get("parameter_size"),
    }
