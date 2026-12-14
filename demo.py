"""Prueba de ejecución con el LLM real: genera ``trazas/traza_demo.json`` y ``.log``.

Escenarios (cada uno en su ``thread_id``):

1. ``pedidos-102``: la pregunta de la consigna y el seguimiento "¿Y el último?".
2. ``multipaso``: nombre de cliente inexacto -> la herramienta falla -> el agente
   reintenta -> pedidos -> detalle (cuatro llamadas encadenadas).
3. ``aclaracion``: "Andes" coincide con dos clientes -> el agente pregunta cuál.

Después se cierra la conexión a SQLite y se abre un grafo nuevo (como si el
proceso se reiniciara) para preguntar en ``pedidos-102`` algo que solo puede
responder con la memoria guardada.

Uso::

    python demo.py
"""

from __future__ import annotations

import asyncio
import sys
from datetime import datetime
from pathlib import Path

from langgraph.checkpoint.sqlite.aio import AsyncSqliteSaver
from pydantic import BaseModel

from agente import abrir_agente, preguntar
from config import ConfiguracionInvalidaError, FaltaVariableError, Settings
from traza import Turno, formatear_log

CARPETA = Path(__file__).resolve().parent / "trazas"

ESCENARIOS: list[tuple[str, str]] = [
    ("pedidos-102", "¿Cuántos pedidos tuvo el cliente 102 y cuál fue el total?"),
    ("pedidos-102", "¿Y el último?"),
    ("multipaso", "¿Qué productos compró Distribuidora Pacífico en su pedido más caro?"),
    ("aclaracion", "¿Cuánto ha gastado Andes en total?"),
    ("aclaracion", "Comercial Los Andes"),
]
TRAS_REINICIO: list[tuple[str, str]] = [
    ("pedidos-102", "Recuérdame de qué cliente hablábamos y qué productos tenía ese último pedido."),
]


class Sesion(BaseModel):
    descripcion: str
    turnos: list[Turno]


class Traza(BaseModel):
    generada: str
    modelo: str
    recursion_limit: int
    checkpointer: str
    sesiones: list[Sesion]


async def borrar_hilos(settings: Settings, hilos: set[str]) -> None:
    """Empieza la demo con hilos vacíos para que la traza sea reproducible."""
    settings.checkpoint_db.parent.mkdir(parents=True, exist_ok=True)
    async with AsyncSqliteSaver.from_conn_string(str(settings.checkpoint_db)) as checkpointer:
        await checkpointer.setup()  # crea las tablas si el archivo es nuevo
        for hilo in hilos:
            await checkpointer.adelete_thread(hilo)


async def _correr(settings: Settings, escenarios: list[tuple[str, str]], descripcion: str) -> Sesion:
    print(f"\n=== {descripcion} ===")
    turnos: list[Turno] = []
    async with abrir_agente(settings) as grafo:
        for hilo, pregunta in escenarios:
            turno = await preguntar(grafo, pregunta, hilo, settings.recursion_limit)
            print(formatear_log(turno), end="\n\n")
            turnos.append(turno)
    return Sesion(descripcion=descripcion, turnos=turnos)


async def main() -> int:
    try:
        settings = Settings.from_env()
        await borrar_hilos(settings, {hilo for hilo, _ in ESCENARIOS + TRAS_REINICIO})
        sesiones = [
            await _correr(settings, ESCENARIOS, "Primera apertura del checkpointer"),
            await _correr(settings, TRAS_REINICIO, "Reapertura: grafo y conexión SQLite nuevos (como tras reiniciar), mismos thread_id"),
        ]
    except (ConfiguracionInvalidaError, FaltaVariableError) as exc:
        print(exc, file=sys.stderr)
        return 1

    traza = Traza(
        generada=datetime.now().isoformat(timespec="seconds"),
        modelo=settings.llm_model,
        recursion_limit=settings.recursion_limit,
        checkpointer=f"AsyncSqliteSaver ({settings.checkpoint_db})",
        sesiones=sesiones,
    )
    CARPETA.mkdir(exist_ok=True)
    (CARPETA / "traza_demo.json").write_text(traza.model_dump_json(indent=2) + "\n", encoding="utf-8")
    encabezado = (
        f"# Traza ReAct · {traza.generada} · modelo {traza.modelo} · "
        f"recursion_limit={traza.recursion_limit} · {traza.checkpointer}\n"
    )
    bloques = [
        f"\n=== {s.descripcion} ===\n\n" + "\n\n".join(formatear_log(t) for t in s.turnos) for s in sesiones
    ]
    (CARPETA / "traza_demo.log").write_text(encabezado + "\n".join(bloques) + "\n", encoding="utf-8")
    print(f"Traza guardada en {CARPETA / 'traza_demo.json'} y traza_demo.log")
    return 0


if __name__ == "__main__":
    sys.exit(asyncio.run(main()))
