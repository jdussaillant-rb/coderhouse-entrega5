from __future__ import annotations

from pathlib import Path

import pytest

import config
from config import ConfiguracionInvalidaError, FaltaVariableError, Settings, crear_llm


@pytest.fixture(autouse=True)
def entorno_limpio(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(config, "load_dotenv", lambda: None)
    for variable in [*config.VARIABLES_DE_ENTORNO, "OPENAI_API_KEY"]:
        monkeypatch.delenv(variable, raising=False)


def test_defaults() -> None:
    settings = Settings.from_env()
    assert settings.llm_model == "gpt-4o-mini"
    assert settings.recursion_limit == 10
    assert settings.checkpoint_db == Path("checkpoints.sqlite")


def test_variables_de_entorno_y_vacias(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("AGENTE_RECURSION_LIMIT", "6")
    monkeypatch.setenv("LLM_MODEL", "  ")
    settings = Settings.from_env()
    assert settings.recursion_limit == 6
    assert settings.llm_model == "gpt-4o-mini"


def test_overrides_tienen_prioridad(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("AGENTE_RECURSION_LIMIT", "6")
    assert Settings.from_env(recursion_limit=12).recursion_limit == 12


def test_error_nombra_la_variable(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("AGENTE_RECURSION_LIMIT", "500")
    with pytest.raises(ConfiguracionInvalidaError, match="AGENTE_RECURSION_LIMIT"):
        Settings.from_env()


def test_crear_llm_exige_api_key() -> None:
    with pytest.raises(FaltaVariableError, match="OPENAI_API_KEY"):
        crear_llm(Settings())


def test_crear_llm_con_api_key(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("OPENAI_API_KEY", "sk-test")
    llm = crear_llm(Settings(llm_model="gpt-4o-mini"))
    assert getattr(llm, "model_name") == "gpt-4o-mini"
