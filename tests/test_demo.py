from __future__ import annotations

from langchain_core.messages import AIMessage
from langchain_core.runnables import RunnableConfig

from agente import abrir_agente, preguntar
from base_datos import BaseDePedidos
from config import Settings
from demo import borrar_hilos
from tests.fakes import ModeloGuionado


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
