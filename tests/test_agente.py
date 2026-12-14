from __future__ import annotations

from langchain_core.messages import AIMessage, AnyMessage, HumanMessage, SystemMessage, ToolMessage
from langchain_core.messages.utils import count_tokens_approximately
from langchain_core.runnables import RunnableConfig

from agente import SISTEMA, abrir_agente, cerrar_llamadas_pendientes, construir_grafo, preguntar, recortar_historial
from base_datos import BaseDePedidos
from config import Settings
from herramientas import crear_herramientas
from tests.fakes import ModeloGuionado, llamada, pide


def _config(thread_id: str) -> RunnableConfig:
    return {"configurable": {"thread_id": thread_id}}


async def test_responde_sin_herramientas_si_el_modelo_no_las_pide(settings: Settings, base: BaseDePedidos) -> None:
    modelo = ModeloGuionado(respuestas=[AIMessage("¡Hola! ¿En qué te ayudo?")])
    async with abrir_agente(settings, modelo, base) as grafo:
        turno = await preguntar(grafo, "Hola", "t1")
    assert turno.respuesta == "¡Hola! ¿En qué te ayudo?"
    assert turno.llamadas_a_herramientas == 0
    assert len(modelo.recibidos) == 1


async def test_modelo_recibe_las_herramientas_y_el_sistema(settings: Settings, base: BaseDePedidos) -> None:
    modelo = ModeloGuionado(respuestas=[AIMessage("ok")])
    async with abrir_agente(settings, modelo, base) as grafo:
        await preguntar(grafo, "Hola", "t1")
    assert modelo.herramientas == ["buscar_clientes", "buscar_pedidos", "detalle_pedido"]
    primero = modelo.recibidos[0][0]
    assert isinstance(primero, SystemMessage) and primero.content == SISTEMA


async def test_ciclo_react_multipaso(settings: Settings, base: BaseDePedidos) -> None:
    """buscar_clientes -> buscar_pedidos -> detalle_pedido -> respuesta (3 vueltas por el ToolNode)."""
    modelo = ModeloGuionado(
        respuestas=[
            pide(llamada("buscar_clientes", "c1", texto="Pacífico"), texto="Busco el ID del cliente."),
            pide(llamada("buscar_pedidos", "c2", cliente_id=105)),
            pide(llamada("detalle_pedido", "c3", pedido_id=5006)),
            AIMessage("El pedido más caro (5006) tuvo tóner y resmas."),
        ]
    )
    async with abrir_agente(settings, modelo, base) as grafo:
        turno = await preguntar(grafo, "¿Qué compró Pacífico en su pedido más caro?", "t1")
        estado = await grafo.aget_state(_config("t1"))
    assert turno.llamadas_a_herramientas == 3
    assert [p.tipo for p in turno.pasos] == [
        "razonamiento", "accion", "observacion", "accion", "observacion", "accion", "observacion", "respuesta",
    ]
    assert [p.nodo for p in turno.pasos if p.tipo == "observacion"] == ["herramientas"] * 3
    assert '"total":131800' in turno.pasos[-2].contenido
    assert turno.respuesta.startswith("El pedido más caro (5006)")
    assert estado.values["herramientas_usadas"] == ["buscar_clientes", "buscar_pedidos", "detalle_pedido"]


async def test_error_de_herramienta_vuelve_al_modelo_y_reintenta(settings: Settings, base: BaseDePedidos) -> None:
    modelo = ModeloGuionado(
        respuestas=[
            pide(llamada("buscar_clientes", "c1", texto="Distribuidora Pacífico")),
            pide(llamada("buscar_clientes", "c2", texto="Pacífico")),
            AIMessage("Es el cliente 105."),
        ]
    )
    async with abrir_agente(settings, modelo, base) as grafo:
        turno = await preguntar(grafo, "¿Cuál es el ID de Distribuidora Pacífico?", "t1")
    assert [p.tipo for p in turno.pasos] == ["accion", "error", "accion", "observacion", "respuesta"]
    error = modelo.recibidos[1][-1]
    assert isinstance(error, ToolMessage) and error.status == "error"
    assert "UNA sola palabra" in error.text and "reintenta" in error.text
    assert turno.respuesta == "Es el cliente 105."


async def test_argumentos_invalidos_tambien_vuelven_al_modelo(settings: Settings, base: BaseDePedidos) -> None:
    modelo = ModeloGuionado(
        respuestas=[
            pide(llamada("buscar_pedidos", "c1", cliente_id=102, estado="cancelado")),
            pide(llamada("buscar_pedidos", "c2", cliente_id=102, estado="anulado")),
            AIMessage("No tiene pedidos anulados."),
        ]
    )
    async with abrir_agente(settings, modelo, base) as grafo:
        turno = await preguntar(grafo, "¿Pedidos cancelados del 102?", "t1")
    assert turno.pasos[1].tipo == "error"
    assert "estado" in turno.pasos[1].contenido
    assert turno.pasos[3].tipo == "observacion"


async def test_pide_aclaracion_si_hay_varios_clientes(settings: Settings, base: BaseDePedidos) -> None:
    modelo = ModeloGuionado(
        respuestas=[
            pide(llamada("buscar_clientes", "c1", texto="Andes")),
            AIMessage("¿Te refieres a Comercial Los Andes SpA o a Transportes Andes Ltda.?"),
            pide(llamada("buscar_pedidos", "c2", cliente_id=103)),
            AIMessage("Comercial Los Andes gastó $43.490."),
        ]
    )
    async with abrir_agente(settings, modelo, base) as grafo:
        primero = await preguntar(grafo, "¿Cuánto gastó Andes?", "t1")
        segundo = await preguntar(grafo, "Comercial Los Andes", "t1")
    assert primero.respuesta.endswith("?")
    assert '"total":43490' in segundo.pasos[1].contenido
    # En el segundo turno el modelo ve la pregunta original y su propia aclaración.
    textos = [m.text for m in modelo.recibidos[2]]
    assert "¿Cuánto gastó Andes?" in textos and primero.respuesta in textos


async def test_memoria_persiste_al_reabrir_el_sqlite(settings: Settings, base: BaseDePedidos) -> None:
    modelo = ModeloGuionado(
        respuestas=[pide(llamada("buscar_pedidos", "c1", cliente_id=102)), AIMessage("3 pedidos por $14.500.")]
    )
    async with abrir_agente(settings, modelo, base) as grafo:
        await preguntar(grafo, "¿Cuántos pedidos tuvo el cliente 102?", "sesion-102")

    assert settings.checkpoint_db.exists()
    otro_modelo = ModeloGuionado(respuestas=[AIMessage("El último fue el 5016."), AIMessage("No sé de qué hablas.")])
    async with abrir_agente(settings, otro_modelo, base) as grafo:  # nueva conexión, nuevo grafo
        await preguntar(grafo, "¿Y el último?", "sesion-102")
        await preguntar(grafo, "¿Y el último?", "otra-sesion")

    mismo_hilo, otro_hilo = otro_modelo.recibidos
    assert [type(m).__name__ for m in mismo_hilo] == [
        "SystemMessage", "HumanMessage", "AIMessage", "ToolMessage", "AIMessage", "HumanMessage",
    ]
    assert "14500" in mismo_hilo[3].text
    assert [m.text for m in otro_hilo[1:]] == ["¿Y el último?"]


async def test_recursion_limit_corta_un_bucle_y_deja_el_hilo_usable(settings: Settings, base: BaseDePedidos) -> None:
    modelo = ModeloGuionado(por_defecto=lambda n: pide(llamada("buscar_pedidos", f"c{n}", cliente_id=102)))
    async with abrir_agente(settings, modelo, base) as grafo:
        turno = await preguntar(grafo, "Pregunta que nunca termina", "t1", recursion_limit=5)
        assert turno.limite_alcanzado
        assert "límite de 5 pasos" in turno.respuesta
        assert len(modelo.recibidos) == 3  # 5 pasos = agente, herramientas, agente, herramientas, agente

        modelo.por_defecto = None
        modelo.respuestas = [AIMessage("Listo.")]
        siguiente = await preguntar(grafo, "Otra pregunta", "t1", recursion_limit=5)
    assert siguiente.respuesta == "Listo."
    # Cada AIMessage con tool_calls del historial tiene sus ToolMessage (si no, la API lo rechaza).
    historial = modelo.recibidos[-1]
    for i, mensaje in enumerate(historial):
        if isinstance(mensaje, AIMessage) and mensaje.tool_calls:
            ids_respondidos = {m.tool_call_id for m in historial[i + 1 :] if isinstance(m, ToolMessage)}
            assert {c["id"] for c in mensaje.tool_calls} <= ids_respondidos


def _conversacion_larga(turnos: int) -> list[AnyMessage]:
    mensajes: list[AnyMessage] = []
    for i in range(turnos):
        mensajes += [
            HumanMessage(f"Pregunta {i} " + "relleno " * 50),
            AIMessage("", tool_calls=[llamada("buscar_pedidos", f"c{i}", cliente_id=102)]),
            ToolMessage("resultado " * 80, tool_call_id=f"c{i}", name="buscar_pedidos"),
            AIMessage(f"Respuesta {i}"),
        ]
    return mensajes


def test_recortar_historial_empieza_en_una_pregunta() -> None:
    mensajes = _conversacion_larga(20)
    recortados = recortar_historial(mensajes, max_tokens=600)
    assert 0 < len(recortados) < len(mensajes)
    assert count_tokens_approximately(recortados) <= 600
    assert isinstance(recortados[0], HumanMessage)
    assert recortados[-1] is mensajes[-1]


def test_recortar_historial_conserva_el_ultimo_turno_aunque_no_quepa() -> None:
    mensajes = _conversacion_larga(3)
    recortados = recortar_historial(mensajes, max_tokens=10)
    assert recortados == mensajes[-4:]


async def test_el_modelo_recibe_el_historial_recortado(base: BaseDePedidos) -> None:
    from langgraph.checkpoint.memory import InMemorySaver

    modelo = ModeloGuionado(por_defecto=lambda n: AIMessage(f"Respuesta {n} " + "texto " * 100))
    grafo = construir_grafo(modelo, crear_herramientas(base), InMemorySaver(), max_tokens_historial=500)
    for i in range(10):
        await preguntar(grafo, f"Pregunta {i}", "t1")
    estado = await grafo.aget_state(_config("t1"))
    assert len(estado.values["messages"]) == 20  # el estado guarda todo
    historial = modelo.recibidos[-1][1:]  # sin el SystemMessage
    assert len(historial) < 20  # al modelo solo le llega lo reciente
    assert count_tokens_approximately(historial) <= 500
    assert modelo.recibidos[-1][-1].text == "Pregunta 9"


async def test_citas_se_validan_contra_las_observaciones_del_hilo(settings: Settings, base: BaseDePedidos) -> None:
    modelo = ModeloGuionado(
        respuestas=[
            pide(llamada("buscar_pedidos", "c1", cliente_id=102)),
            AIMessage("3 pedidos por $14.500 [pedido 5003] [pedido 5009] [pedido 5016]."),
            AIMessage("El último fue el [pedido 5016]; antes hubo uno inventado [pedido 5099]."),
        ]
    )
    async with abrir_agente(settings, modelo, base) as grafo:
        primero = await preguntar(grafo, "¿Pedidos del 102?", "t1")
        de_memoria = await preguntar(grafo, "¿Y el último?", "t1")  # sin herramientas en este turno
    assert primero.citas == [5003, 5009, 5016]
    assert primero.citas_sin_respaldo == []
    assert de_memoria.llamadas_a_herramientas == 0
    assert de_memoria.citas == [5016, 5099]
    assert de_memoria.citas_sin_respaldo == [5099]


async def test_una_cita_de_un_pedido_que_fallo_no_tiene_respaldo(settings: Settings, base: BaseDePedidos) -> None:
    modelo = ModeloGuionado(
        respuestas=[pide(llamada("detalle_pedido", "c1", pedido_id=5099)), AIMessage("No existe [pedido 5099].")]
    )
    async with abrir_agente(settings, modelo, base) as grafo:
        turno = await preguntar(grafo, "¿Qué tenía el pedido 5099?", "t1")
    assert turno.citas_sin_respaldo == [5099]


async def test_turno_interrumpido_no_rompe_el_hilo(settings: Settings, base: BaseDePedidos) -> None:
    """Simula un Ctrl-C entre el pedido de herramienta y su respuesta, persistido en SQLite."""
    async with abrir_agente(settings, ModeloGuionado(), base) as grafo:
        huerfana = pide(llamada("buscar_pedidos", "c1", cliente_id=102))
        await grafo.aupdate_state(_config("t1"), {"messages": [HumanMessage("¿Pedidos?"), huerfana]}, as_node="agente")

    modelo = ModeloGuionado(respuestas=[AIMessage("Listo.")])
    async with abrir_agente(settings, modelo, base) as grafo:
        turno = await preguntar(grafo, "Otra pregunta", "t1")
    assert turno.respuesta == "Listo."
    tipos = [type(m).__name__ for m in modelo.recibidos[0]]
    assert tipos == ["SystemMessage", "HumanMessage", "AIMessage", "ToolMessage", "HumanMessage"]
    cancelada = modelo.recibidos[0][3]
    assert isinstance(cancelada, ToolMessage) and cancelada.tool_call_id == "c1" and "interrumpió" in cancelada.text


async def test_cerrar_llamadas_pendientes_no_toca_un_hilo_sano(settings: Settings, base: BaseDePedidos) -> None:
    async with abrir_agente(settings, ModeloGuionado(respuestas=[AIMessage("Hola.")]), base) as grafo:
        await preguntar(grafo, "Hola", "t1")
        antes = await grafo.aget_state(_config("t1"))
        assert await cerrar_llamadas_pendientes(grafo, _config("t1"), "x") == 0
        despues = await grafo.aget_state(_config("t1"))
    assert despues.config == antes.config  # no se creó un checkpoint nuevo
