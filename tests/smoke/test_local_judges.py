import json
from importlib.util import find_spec

import pytest

from raglab.config import GenerationConfig, OllamaConfig
from raglab.evaluation.optional import optional_faithfulness
from raglab.utilities.ollama import OllamaClient


@pytest.mark.parametrize("framework", ["ragas", "deepeval"])
def test_local_faithfulness(framework):
    if find_spec(framework) is None:
        pytest.skip("optional judges extra is unavailable")
    with OllamaClient(OllamaConfig()) as client:
        score, trace = optional_faithfulness(
            framework,
            client,
            GenerationConfig(context_window=8192),
            question="At what time does the field station open?",
            answer="The station opens at 08:30.",
            passages=["The field station opens at 08:30 each weekday."],
        )
    print(
        json.dumps(
            {"framework": framework, "score": score, "llm_calls": trace.llm_calls}
        )
    )
    assert score is not None and 0 <= score <= 1 and trace.llm_calls > 0
