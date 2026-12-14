from __future__ import annotations

from langchain_core.messages import AIMessage, HumanMessage, ToolMessage

from tests.fakes import llamada
from traza import Paso, Turno, formatear_log, pasos_de_mensaje


def test_ai_con_texto_y_llamadas_genera_razonamiento_y_acciones() -> None:
    mensaje = AIMessage("Busco los pedidos.", tool_calls=[llamada("buscar_pedidos", "c1", cliente_id=102)])
    pasos = pasos_de_mensaje("agente", mensaje)
    assert [p.tipo for p in pasos] == ["razonamiento", "accion"]
    assert pasos[1].contenido == "buscar_pedidos(cliente_id=102)"
    assert pasos[1].argumentos == {"cliente_id": 102}


def test_tool_message_con_error() -> None:
    pasos = pasos_de_mensaje("herramientas", ToolMessage("ERROR: x", tool_call_id="c1", name="detalle_pedido", status="error"))
    assert pasos == [Paso(nodo="herramientas", tipo="error", contenido="ERROR: x", herramienta="detalle_pedido")]


def test_ai_sin_llamadas_es_respuesta_y_human_se_ignora() -> None:
    assert pasos_de_mensaje("agente", AIMessage("Listo"))[0].tipo == "respuesta"
    assert pasos_de_mensaje("agente", HumanMessage("hola")) == []


def test_formatear_log() -> None:
    turno = Turno(
        thread_id="demo",
        pregunta="¿Cuántos pedidos tuvo el cliente 102?",
        pasos=[
            Paso(nodo="agente", tipo="accion", contenido="buscar_pedidos(cliente_id=102)"),
            Paso(nodo="herramientas", tipo="observacion", contenido='{"cantidad": 3}'),
            Paso(nodo="agente", tipo="respuesta", contenido="Tuvo 3."),
        ],
        respuesta="Tuvo 3.\nFin.",
        llamadas_a_herramientas=1,
    )
    assert formatear_log(turno).splitlines() == [
        '[demo] Usuario: "¿Cuántos pedidos tuvo el cliente 102?"',
        "  → El agente decide usar la herramienta: buscar_pedidos(cliente_id=102)",
        '  → La herramienta devuelve: {"cantidad": 3}',
        '  Respuesta: "Tuvo 3.',
        '    Fin."',
        "  (1 llamada(s) a herramientas · 0.0 s)",
    ]
