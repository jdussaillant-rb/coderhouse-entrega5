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
    assert settings.recursion_limit == 12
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


def _variables_de_env_example() -> dict[str, str]:
    ruta = Path(__file__).resolve().parent.parent / ".env.example"
    lineas = (l.strip() for l in ruta.read_text(encoding="utf-8").splitlines())
    return dict(l.split("=", 1) for l in lineas if l and not l.startswith("#"))


def test_env_example_documenta_todas_las_variables() -> None:
    assert set(_variables_de_env_example()) == {*config.VARIABLES_DE_ENTORNO, "OPENAI_API_KEY"}


def test_env_example_funciona_tal_cual(monkeypatch: pytest.MonkeyPatch) -> None:
    """Copiar .env.example y completar solo la API key debe bastar: los vacíos usan defaults válidos."""
    for variable, valor in _variables_de_env_example().items():
        monkeypatch.setenv(variable, valor)
    assert Settings.from_env() == Settings()


def test_env_example_anuncia_los_defaults_reales() -> None:
    texto = (Path(__file__).resolve().parent.parent / ".env.example").read_text(encoding="utf-8")
    s = Settings()
    for default in (s.llm_model, str(s.checkpoint_db), f"default: {s.recursion_limit})", f"default: {s.max_tokens_historial})"):
        assert default in texto, default
