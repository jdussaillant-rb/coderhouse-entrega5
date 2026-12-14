from __future__ import annotations

from pathlib import Path

from langchain_core.messages import AIMessage
from langchain_core.runnables import RunnableConfig

from agente import abrir_agente, preguntar
from base_datos import BaseDePedidos
from config import Settings
from demo import (
    PRIMERA_SESION,
    TRAS_REAPERTURA,
    Escenario,
    Resultado,
    Sesion,
    Traza,
    Verificacion,
    borrar_hilos,
    guardar,
    resumir,
    verificar,
)
from tests.fakes import ModeloGuionado
from traza import Paso, Turno


async def test_borrar_hilos_en_un_sqlite_nuevo(settings: Settings) -> None:
    await borrar_hilos(settings, {"x"})
    assert settings.checkpoint_db.exists()


async def test_borrar_hilos_solo_borra_los_indicados(settings: Settings, base: BaseDePedidos) -> None:
    modelo = ModeloGuionado(respuestas=[AIMessage("uno"), AIMessage("dos")])
    async with abrir_agente(settings, modelo, base) as grafo:
        await preguntar(grafo, "hola", "borrar")
        await preguntar(grafo, "hola", "conservar")
    await borrar_hilos(settings, {"borrar"})
    async with abrir_agente(settings, ModeloGuionado(), base) as grafo:
        def config(hilo: str) -> RunnableConfig:
            return {"configurable": {"thread_id": hilo}}

        assert (await grafo.aget_state(config("borrar"))).values == {}
        assert len((await grafo.aget_state(config("conservar"))).values["messages"]) == 2


def _turno(**campos: object) -> Turno:
    pasos = [
        Paso(nodo="agente", tipo="accion", contenido="", herramienta="buscar_clientes", argumentos={"texto": "X"}),
        Paso(nodo="herramientas", tipo="error", contenido="ERROR"),
        Paso(nodo="agente", tipo="accion", contenido="", herramienta="buscar_pedidos", argumentos={"cliente_id": 105}),
        Paso(nodo="herramientas", tipo="observacion", contenido="{}"),
    ]
    base: dict[str, object] = {
        "thread_id": "t", "pregunta": "p", "pasos": pasos, "respuesta": "Total $131.800 [pedido 5006]",
        "llamadas_a_herramientas": 2, "citas": [5006],
    }
    return Turno.model_validate(base | campos)


def test_verificar_todo_ok() -> None:
    escenario = Escenario(
        hilo="t", pregunta="p", demuestra="d", min_llamadas=2, max_llamadas=3,
        herramientas=["buscar_clientes", "buscar_pedidos"], argumentos={"cliente_id": 105},
        con_error=True, contiene=["131.800"], citas=[5006],
    )
    verificaciones = verificar(escenario, _turno())
    assert all(v.ok for v in verificaciones), verificaciones
    assert len(verificaciones) == 10


def test_verificar_detecta_cada_falla() -> None:
    escenario = Escenario(
        hilo="t", pregunta="p", demuestra="d", max_llamadas=0, herramientas=["detalle_pedido"],
        argumentos={"estado": "pendiente"}, pregunta_al_usuario=True, contiene=["Tóner"], citas=[5016],
    )
    fallidas = {v.criterio for v in verificar(escenario, _turno(citas_sin_respaldo=[5006], limite_alcanzado=True)) if not v.ok}
    assert fallidas == {
        "citas respaldadas por la traza", "límite de pasos no alcanzado", "<= 0 llamadas (2)", "usa detalle_pedido",
        "llama con estado='pendiente'", "pregunta al usuario", "responde 'Tóner'", "cita [pedido 5016]",
    }


def test_escenarios_cubren_los_criterios() -> None:
    escenarios = PRIMERA_SESION + TRAS_REAPERTURA
    assert any(e.max_llamadas == 0 for e in escenarios)  # autonomía: a veces no usa herramientas
    assert any(e.con_error and e.min_llamadas >= 2 for e in escenarios)  # ciclo de retorno
    assert any(e.pregunta_al_usuario for e in escenarios)  # aclaración
    assert any(e.limite for e in escenarios)  # recursion_limit
    assert {e.hilo for e in TRAS_REAPERTURA} <= {e.hilo for e in PRIMERA_SESION}  # memoria tras reabrir


def test_guardar_escribe_json_y_log(tmp_path: Path) -> None:
    turno = _turno()
    resultado = Resultado(demuestra="d", turno=turno, verificaciones=[Verificacion(criterio="c", ok=True)])
    sesiones = [Sesion(descripcion="S1", resultados=[resultado])]
    traza = Traza(
        generada="2026-12-14T00:00:00", modelo="m", recursion_limit=10, checkpointer="x",
        resumen=resumir(sesiones), sesiones=sesiones,
    )
    guardar(traza, tmp_path / "trazas")
    assert Traza.model_validate_json((tmp_path / "trazas" / "traza_demo.json").read_text()) == traza
    log = (tmp_path / "trazas" / "traza_demo.log").read_text()
    assert "verificaciones 1/1" in log and "# d" in log and "✓ c" in log
