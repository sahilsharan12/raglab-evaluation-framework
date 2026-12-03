"""Lazy local CPU cross-encoder, with joint query/passage tokenization."""

from functools import lru_cache
from pathlib import Path

import numpy as np

from raglab.retrieval.local import ranked


@lru_cache(maxsize=2)
def _load(model: Path, tokenizer: Path, revision: tuple[int, ...]):
    try:
        import onnxruntime as ort
        from tokenizers import Tokenizer
    except ImportError as exc:
        raise ValueError("Cross-encoder requires the retrieval extra") from exc
    options = ort.SessionOptions()
    options.intra_op_num_threads = 2
    options.inter_op_num_threads = 1
    session = ort.InferenceSession(
        str(model), sess_options=options, providers=["CPUExecutionProvider"]
    )
    encoder = Tokenizer.from_file(str(tokenizer))
    encoder.enable_truncation(max_length=512)
    encoder.enable_padding(pad_id=encoder.token_to_id("[PAD]") or 0)
    return session, encoder


def cross_encode(
    question, results, model: Path | None, tokenizer: Path | None, limit: int
):
    if (
        model is None
        or tokenizer is None
        or not model.is_file()
        or not tokenizer.is_file()
    ):
        raise ValueError(
            "Configure existing local cross_encoder_model and cross_encoder_tokenizer files"
        )
    if not results:
        return []
    revision = tuple(
        value
        for path in (model, tokenizer)
        for value in (path.stat().st_mtime_ns, path.stat().st_size)
    )
    session, encoder = _load(model.resolve(), tokenizer.resolve(), revision)
    encodings = encoder.encode_batch(
        [(question, result.chunk.text) for result in results]
    )
    arrays = {
        "input_ids": [item.ids for item in encodings],
        "attention_mask": [item.attention_mask for item in encodings],
        "token_type_ids": [item.type_ids for item in encodings],
    }
    inputs = {
        spec.name: np.asarray(arrays[spec.name], dtype=np.int64)
        for spec in session.get_inputs()
    }
    logits = np.asarray(session.run(["logits"], inputs)[0])
    if (
        logits.shape not in {(len(results),), (len(results), 1)}
        or not np.isfinite(logits).all()
    ):
        raise ValueError(
            "Cross-encoder must return one finite relevance logit per pair"
        )
    return ranked(
        [
            (row.chunk, float(score))
            for row, score in zip(results, logits.ravel(), strict=True)
        ],
        limit,
    )
