from __future__ import annotations

from langchain_core.messages import AIMessage, HumanMessage, ToolMessage

from tests.fakes import llamada
from traza import Paso, Turno, extraer_citas, formatear_log, pasos_de_mensaje, pedidos_observados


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
        respuesta="Tuvo 3 [pedido 5003].\nFin.",
        llamadas_a_herramientas=1,
        citas=[5003, 5099],
        citas_sin_respaldo=[5099],
    )
    assert formatear_log(turno).splitlines() == [
        '[demo] Usuario: "¿Cuántos pedidos tuvo el cliente 102?"',
        "  → El agente decide usar la herramienta: buscar_pedidos(cliente_id=102)",
        '  → La herramienta devuelve: {"cantidad": 3}',
        "  → Sin más tool_calls: tools_condition → END",
        '  Respuesta: "Tuvo 3 [pedido 5003].',
        '    Fin."',
        "  Citas: respaldadas por la traza: 5003 · SIN RESPALDO: 5099",
        "  (1 llamada(s) a herramientas · 0.0 s)",
    ]


def test_extraer_citas() -> None:
    texto = "Total $14.500 [pedido 5003] [pedido 5009] [Pedidos 5016, 5003 y 5004]; el monto $5.160 no es cita."
    assert extraer_citas(texto) == [5003, 5009, 5016, 5004]
    assert extraer_citas("[pedido 5003 del 2026-02-18] [pedido ID 5009] [pedidos 5003, 2026-02-18]") == []
    assert extraer_citas("sin citas") == []


def test_pedidos_observados_ignora_errores_y_otros_mensajes() -> None:
    mensajes = [
        HumanMessage('"pedido_id": 1111'),
        ToolMessage('{"pedidos":[{"pedido_id":5003},{"pedido_id": 5009}]}', tool_call_id="c1"),
        ToolMessage('"pedido_id": 5099', tool_call_id="c2", status="error"),
    ]
    assert pedidos_observados(mensajes) == {5003, 5009}


def test_log_sin_herramientas_no_agrega_linea_de_decision() -> None:
    log = formatear_log(Turno(thread_id="t", pregunta="Hola", respuesta="Hola."))
    assert "tools_condition" not in log and "Citas" not in log


def test_la_cita_de_la_base_se_reconoce() -> None:
    from base_datos import formato_cita

    assert extraer_citas(f"Fuentes: {formato_cita(5014)}") == [5014]
