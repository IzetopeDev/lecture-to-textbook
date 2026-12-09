import logging

import ollama
import pytest

from ltnapp.helpers import DLOG
from ltnapp.model_client import LocalModel
from ltnapp.settings import ModelDefaults


def _is_model_loaded(client: ollama.Client, model_name: str) -> bool:
    ps = client.ps()
    models = getattr(ps, "models", None)
    if models is None and isinstance(ps, dict):
        models = ps.get("models", [])
    for entry in models or []:
        name = getattr(entry, "model", None) or getattr(entry, "name", None)
        if name is None and isinstance(entry, dict):
            name = entry.get("model") or entry.get("name")
        if name and (name == model_name or name.split(":", 1)[0] == model_name):
            return True
    return False


@pytest.fixture
def default_model() -> LocalModel:
    return LocalModel(verbose=True)


@pytest.mark.heavy
def test_default_model_init(caplog: pytest.LogCaptureFixture):
    with caplog.at_level(logging.DEBUG, logger="LTNApp"), LocalModel(verbose=True) as model:
        assert model
        assert isinstance(model, LocalModel)

        # assert Local Model has all valid and working default values.
        assert model.model_name == ModelDefaults.MODEL
        assert model.host == ModelDefaults.LOCALHOST_URL.strip().rstrip("/")
        assert model._enable_thinking == ModelDefaults.ENABLE_THINKING
        assert model._timeout == ModelDefaults.TIMEOUT
        assert model._default_options["num_ctx"] == ModelDefaults.NUM_CTX
        assert model._default_options["temperature"] == ModelDefaults.TEMPERATURE
        assert model._default_options["top_p"] == ModelDefaults.TOP_P
        assert model._default_options["top_k"] == ModelDefaults.TOP_K
        assert model._default_options["repeat_penalty"] == ModelDefaults.REPEAT_PENALTY
        if ModelDefaults.MAX_OUTPUT_TOKENS is not None:
            assert model._default_options["num_predict"] == ModelDefaults.MAX_OUTPUT_TOKENS

        assert f"Configured Ollama LocalModel '{model.model_name}'" in caplog.text

        caplog.clear()


@pytest.mark.heavy
def test_default_model_query(caplog: pytest.LogCaptureFixture, default_model: LocalModel):
    with caplog.at_level(logging.DEBUG, logger="LTNApp"):
        result = default_model.query(
            'return: "this is a successful query: " and add any greeting message of your choice with a joke',
            stream=True,
        )

        stripped_result = result["text"].strip().lower()
        DLOG.debug(f"stripped result(DURING TEST) :>> {stripped_result}")

        assert result["text"]
        assert "this is a successful query" in stripped_result
        assert result["raw"] is not None
        assert f"Querying Ollama model='{default_model.model_name}'" in caplog.text
        assert "Ollama response: prompt_tokens=" in caplog.text

        caplog.clear()
        default_model.unload()
        assert f"Unloaded Ollama model '{default_model.model_name}' from memory." in caplog.text


@pytest.mark.heavy
def test_default_model_unload(caplog: pytest.LogCaptureFixture, default_model: LocalModel):
    with caplog.at_level(logging.DEBUG, logger="LTNApp"):
        default_model.query("Reply with 'ok'.", max_output_tokens=8, stream=True)

        assert _is_model_loaded(default_model._client, default_model.model_name), (
            f"Expected '{default_model.model_name}' to be loaded in VRAM/RAM after query."
        )

        caplog.clear()
        default_model.unload()
        assert f"Unloaded Ollama model '{default_model.model_name}' from memory." in caplog.text
        assert not _is_model_loaded(default_model._client, default_model.model_name), (
            f"Expected '{default_model.model_name}' to be evicted from VRAM/RAM after unload()."
        )
