"""Agente ReAct con LangGraph y memoria persistente en SQLite.

Grafo::

    START ─► agente ──tools_condition──► herramientas ─┐
               ▲  └──────(sin tool_calls)──► END       │
               └───────────────────────────────────────┘

- ``agente``: el LLM con ``bind_tools`` decide solo si llama a una herramienta
  (no hay ``if/else`` sobre la pregunta). Antes de llamarlo se recorta el
  historial (``trim_messages``) para que el contexto no crezca sin límite.
- ``herramientas``: ``ToolNode`` ejecuta las llamadas. Si una falla, el error
  vuelve al modelo como ``ToolMessage`` y el ciclo le permite reintentar o
  pedir una aclaración.
- Persistencia: ``AsyncSqliteSaver`` (la versión asíncrona de ``SqliteSaver``)
  guarda el estado por ``thread_id``; el mismo hilo recuerda la conversación
  incluso tras reiniciar el proceso.
- ``recursion_limit`` pone techo a los pasos de cada pregunta.

Uso::

    python agente.py "¿Cuántos pedidos tuvo el cliente 102 y cuál fue el total?" --thread demo
    python agente.py --thread demo          # modo conversación
"""

from __future__ import annotations

import argparse
import asyncio
import operator
import sys
import time
from collections.abc import AsyncIterator, Sequence
from contextlib import asynccontextmanager
from typing import Annotated, Any

from langchain_core.language_models import BaseChatModel
from langchain_core.messages import (
    AIMessage,
    AnyMessage,
    BaseMessage,
    HumanMessage,
    SystemMessage,
    ToolMessage,
    trim_messages,
)
from langchain_core.messages.utils import count_tokens_approximately
from langchain_core.runnables import RunnableConfig
from langchain_core.tools import BaseTool, ToolException
from langgraph.checkpoint.base import BaseCheckpointSaver
from langgraph.checkpoint.sqlite.aio import AsyncSqliteSaver
from langgraph.errors import GraphRecursionError
from langgraph.graph import END, START, MessagesState, StateGraph
from langgraph.graph.state import CompiledStateGraph
from langgraph.prebuilt import ToolNode, tools_condition

from base_datos import BaseDePedidos
from config import ConfiguracionInvalidaError, FaltaVariableError, Settings, crear_llm
from herramientas import crear_herramientas
from traza import Turno, formatear_log, pasos_de_mensaje

SISTEMA = """Eres el asistente de ventas de Papelera Austral, una distribuidora de artículos de oficina.
Respondes en español preguntas sobre clientes y pedidos usando SOLO los datos de las herramientas.

Reglas:
- Nunca inventes IDs, montos ni productos: si no los tienes, consúltalos con una herramienta.
- Si te falta un dato para la siguiente consulta (por ejemplo el ID de un cliente nombrado), obtenlo
  primero con otra herramienta: puedes encadenar varias llamadas antes de responder.
- Antes de cada llamada escribe en una línea breve qué buscas y por qué.
- Si una herramienta devuelve un error, NO te rindas al primer intento: sigue la sugerencia del error,
  corrige los argumentos y vuelve a llamarla. Solo si tras el segundo intento sigue sin resultado, o si
  hay varios clientes posibles, pregunta al usuario en vez de adivinar.
- Usa el contexto de la conversación para preguntas de seguimiento ("¿y el último?").
- Responde breve, con montos en pesos chilenos con punto de miles (por ejemplo $14.500) y cita los
  IDs de los pedidos que respaldan la respuesta (por ejemplo "pedido 5009")."""


class EstadoAgente(MessagesState):
    """Estado del grafo: los mensajes (reducer ``add_messages``) más el registro de herramientas.

    LangGraph nunca muta el estado: cada nodo devuelve solo lo nuevo y el reducer
    lo combina. ``herramientas_usadas`` se acumula con ``operator.add`` a lo
    largo de todo el hilo.
    """

    herramientas_usadas: Annotated[list[str], operator.add]


type Grafo = CompiledStateGraph[EstadoAgente, None, EstadoAgente, EstadoAgente]


def recortar_historial(mensajes: Sequence[BaseMessage], max_tokens: int) -> list[BaseMessage]:
    """Últimos mensajes que caben en ``max_tokens`` (aprox.), empezando en una pregunta del usuario.

    Empezar en un ``HumanMessage`` evita mandar un ``ToolMessage`` huérfano (sin su
    ``AIMessage`` con la llamada), que la API rechaza. El estado guardado no se
    toca: solo se acota lo que recibe el modelo. Si ni el último turno cabe, se
    envía el turno completo desde la última pregunta.
    """
    recortados = trim_messages(
        list(mensajes),
        max_tokens=max_tokens,
        token_counter=count_tokens_approximately,
        strategy="last",
        start_on="human",
        allow_partial=False,
    )
    if recortados:
        return recortados
    ultima_pregunta = max((i for i, m in enumerate(mensajes) if isinstance(m, HumanMessage)), default=0)
    return list(mensajes[ultima_pregunta:])


def manejar_error_de_herramienta(error: ToolException) -> str:
    """Mensaje que recibe el modelo cuando una herramienta falla (argumentos inválidos o sin resultado).

    Cualquier otra excepción (un bug) no se captura y detiene la ejecución.
    """
    return f"ERROR: {error}\nCorrige los argumentos y reintenta, o pide una aclaración al usuario."


def construir_grafo(
    llm: BaseChatModel,
    herramientas: Sequence[BaseTool],
    checkpointer: BaseCheckpointSaver[Any] | None,
    max_tokens_historial: int = 3000,
) -> Grafo:
    """StateGraph: nodo del modelo + ToolNode unidos por ``tools_condition``."""
    llm_con_herramientas = llm.bind_tools(herramientas)

    # El parámetro se llama ``state`` porque así lo exige el protocolo de nodos de LangGraph.
    async def agente(state: EstadoAgente) -> dict[str, Any]:
        historial = recortar_historial(state["messages"], max_tokens_historial)
        respuesta = await llm_con_herramientas.ainvoke([SystemMessage(SISTEMA), *historial])
        if not isinstance(respuesta, AIMessage):  # pragma: no cover - contrato de los chat models
            raise TypeError(f"el modelo devolvió {type(respuesta).__name__}, se esperaba AIMessage")
        return {"messages": [respuesta], "herramientas_usadas": [c["name"] for c in respuesta.tool_calls]}

    grafo = StateGraph(EstadoAgente)
    grafo.add_node("agente", agente)
    grafo.add_node("herramientas", ToolNode(herramientas, handle_tool_errors=manejar_error_de_herramienta))
    grafo.add_edge(START, "agente")
    grafo.add_conditional_edges("agente", tools_condition, {"tools": "herramientas", END: END})
    grafo.add_edge("herramientas", "agente")
    return grafo.compile(checkpointer=checkpointer)


@asynccontextmanager
async def abrir_agente(
    settings: Settings,
    llm: BaseChatModel | None = None,
    base: BaseDePedidos | None = None,
) -> AsyncIterator[Grafo]:
    """Grafo compilado con ``AsyncSqliteSaver`` sobre ``settings.checkpoint_db``.

    La conexión a SQLite se cierra al salir del ``async with``; los hilos quedan
    guardados en el archivo y se recuperan al volver a abrirlo.
    """
    settings.checkpoint_db.parent.mkdir(parents=True, exist_ok=True)
    async with AsyncSqliteSaver.from_conn_string(str(settings.checkpoint_db)) as checkpointer:
        yield construir_grafo(
            llm or crear_llm(settings),
            crear_herramientas(base or BaseDePedidos.desde_json()),
            checkpointer,
            settings.max_tokens_historial,
        )


def _aviso_limite(recursion_limit: int) -> str:
    return (
        f"No llegué a una respuesta dentro del límite de {recursion_limit} pasos. "
        "¿Puedes acotar la pregunta (por ejemplo, indicando el cliente o el pedido)?"
    )


async def _cerrar_turno_cortado(grafo: Grafo, config: RunnableConfig, aviso: str) -> None:
    """Deja el hilo en un estado válido tras un ``GraphRecursionError``.

    Si el corte ocurrió después de que el modelo pidió herramientas, el historial
    queda con llamadas sin respuesta y la API rechazaría el siguiente turno. Se
    responden como canceladas y se agrega el aviso final.
    """
    estado = await grafo.aget_state(config)
    mensajes: list[AnyMessage] = estado.values.get("messages", [])
    pendientes = mensajes[-1].tool_calls if mensajes and isinstance(mensajes[-1], AIMessage) else []
    cierre: list[AnyMessage] = [
        ToolMessage(content="Cancelada: se alcanzó el límite de pasos.", tool_call_id=c["id"] or "", name=c["name"], status="error")
        for c in pendientes
    ]
    cierre.append(AIMessage(content=aviso))
    await grafo.aupdate_state(config, {"messages": cierre}, as_node="agente")


async def preguntar(grafo: Grafo, pregunta: str, thread_id: str, recursion_limit: int = 10) -> Turno:
    """Ejecuta un turno en el hilo ``thread_id`` y devuelve su traza ReAct."""
    config: RunnableConfig = {"configurable": {"thread_id": thread_id}, "recursion_limit": recursion_limit}
    turno = Turno(thread_id=thread_id, pregunta=pregunta)
    inicio = time.perf_counter()
    try:
        async for actualizacion in grafo.astream(
            EstadoAgente(messages=[HumanMessage(pregunta)], herramientas_usadas=[]), config, stream_mode="updates"
        ):
            for nodo, cambios in actualizacion.items():
                for mensaje in (cambios or {}).get("messages", []):
                    turno.pasos.extend(pasos_de_mensaje(nodo, mensaje))
    except GraphRecursionError:
        turno.limite_alcanzado = True
        turno.respuesta = _aviso_limite(recursion_limit)
        await _cerrar_turno_cortado(grafo, config, turno.respuesta)
    else:
        respuestas = [p.contenido for p in turno.pasos if p.tipo == "respuesta"]
        turno.respuesta = respuestas[-1] if respuestas else ""
    turno.llamadas_a_herramientas = sum(1 for p in turno.pasos if p.tipo == "accion")
    turno.duracion_s = round(time.perf_counter() - inicio, 2)
    return turno


async def _main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Agente de pedidos con memoria persistente (LangGraph).")
    parser.add_argument("pregunta", nargs="?", help="Pregunta única; sin ella se abre una conversación.")
    parser.add_argument("--thread", default="principal", help="ID del hilo de conversación (default: principal).")
    args = parser.parse_args(argv)
    try:
        settings = Settings.from_env()
        async with abrir_agente(settings) as grafo:
            if args.pregunta:
                print(formatear_log(await preguntar(grafo, args.pregunta, args.thread, settings.recursion_limit)))
                return 0
            print(f"Hilo '{args.thread}'. Escribe tu pregunta (vacío para salir).")
            while pregunta := (await asyncio.to_thread(input, "> ")).strip():
                print(formatear_log(await preguntar(grafo, pregunta, args.thread, settings.recursion_limit)))
            return 0
    except (ConfiguracionInvalidaError, FaltaVariableError) as exc:
        print(exc, file=sys.stderr)
        return 1
    except (EOFError, KeyboardInterrupt):
        return 0


if __name__ == "__main__":
    sys.exit(asyncio.run(_main()))
