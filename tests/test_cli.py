from __future__ import annotations

from pathlib import Path

import httpx2
import openai
import pytest
from langchain_core.language_models import BaseChatModel
from langchain_core.messages import AIMessage

import agente
from agente import describir_error_de_api
from tests.fakes import ModeloGuionado

_PETICION = httpx2.Request("POST", "https://api.openai.com/v1/chat/completions")


def _error(clase: type[openai.APIStatusError], codigo: int) -> openai.APIStatusError:
    return clase("x", response=httpx2.Response(codigo, request=_PETICION), body=None)


@pytest.fixture(autouse=True)
def sqlite_temporal(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    monkeypatch.setenv("AGENTE_CHECKPOINT_DB", str(tmp_path / "cli.sqlite"))


def _usar_modelo(monkeypatch: pytest.MonkeyPatch, modelo: BaseChatModel) -> None:
    monkeypatch.setattr(agente, "crear_llm", lambda settings: modelo)


async def test_pregunta_unica_imprime_la_traza(monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]) -> None:
    _usar_modelo(monkeypatch, ModeloGuionado(respuestas=[AIMessage("Hola.")]))
    assert await agente._main(["Hola", "--thread", "cli"]) == 0
    assert '[cli] Usuario: "Hola"' in capsys.readouterr().out


async def test_pregunta_vacia_se_rechaza() -> None:
    with pytest.raises(SystemExit) as salida:
        await agente._main(["   "])
    assert salida.value.code == 2


async def test_error_de_api_sin_traceback(monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]) -> None:
    def fallar(_: int) -> AIMessage:
        raise _error(openai.AuthenticationError, 401)

    _usar_modelo(monkeypatch, ModeloGuionado(por_defecto=fallar))
    assert await agente._main(["Hola"]) == 1
    assert "OPENAI_API_KEY" in capsys.readouterr().err


def test_describir_error_de_api() -> None:
    assert "LLM_MODEL" in describir_error_de_api(_error(openai.NotFoundError, 404))
    assert "conexión" in describir_error_de_api(openai.APIConnectionError(request=_PETICION))
    assert "Error de la API" in describir_error_de_api(_error(openai.RateLimitError, 429))
