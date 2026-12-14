"""Modelo de chat guionado: devuelve respuestas fijas y registra lo que recibe."""

from __future__ import annotations

from collections.abc import Callable, Sequence
from typing import Any

from langchain_core.callbacks import CallbackManagerForLLMRun
from langchain_core.language_models import BaseChatModel, LanguageModelInput
from langchain_core.messages import AIMessage, BaseMessage
from langchain_core.outputs import ChatGeneration, ChatResult
from langchain_core.runnables import Runnable
from langchain_core.tools import BaseTool
from pydantic import Field


def llamada(nombre: str, id_: str, **args: Any) -> dict[str, Any]:
    """Tool call en el formato de LangChain."""
    return {"name": nombre, "args": args, "id": id_, "type": "tool_call"}


def pide(*llamadas: dict[str, Any], texto: str = "") -> AIMessage:
    """Respuesta del modelo que pide una o más herramientas."""
    return AIMessage(content=texto, tool_calls=list(llamadas))


class ModeloGuionado(BaseChatModel):
    """Devuelve ``respuestas`` en orden; si se agotan, usa ``por_defecto`` (si existe)."""

    respuestas: list[AIMessage] = Field(default_factory=list)
    por_defecto: Callable[[int], AIMessage] | None = None
    recibidos: list[list[BaseMessage]] = Field(default_factory=list)
    herramientas: list[str] = Field(default_factory=list)

    @property
    def _llm_type(self) -> str:
        return "guionado"

    def bind_tools(
        self,
        tools: Sequence[dict[str, Any] | type | Callable[..., Any] | BaseTool],
        *,
        tool_choice: str | None = None,
        **kwargs: Any,
    ) -> Runnable[LanguageModelInput, AIMessage]:
        self.herramientas = [t.name for t in tools if isinstance(t, BaseTool)]
        return self

    def _generate(
        self,
        messages: list[BaseMessage],
        stop: list[str] | None = None,
        run_manager: CallbackManagerForLLMRun | None = None,
        **kwargs: Any,
    ) -> ChatResult:
        self.recibidos.append(list(messages))
        if self.respuestas:
            mensaje = self.respuestas.pop(0)
        elif self.por_defecto is not None:
            mensaje = self.por_defecto(len(self.recibidos))
        else:
            raise AssertionError("el modelo guionado se quedó sin respuestas")
        return ChatResult(generations=[ChatGeneration(message=mensaje.model_copy())])
