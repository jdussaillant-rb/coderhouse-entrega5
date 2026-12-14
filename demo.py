"""Prueba de ejecución con el LLM real: genera ``trazas/traza_demo.json`` y ``.log``.

Cada escenario dice qué criterio de la consigna demuestra y qué se verifica de
forma automática sobre su traza (herramientas usadas, error y reintento, citas
respaldadas, montos esperados...). Así la demo no depende de leer la salida a
ojo, y una corrida con verificaciones fallidas termina con código 1.

La segunda sesión cierra la conexión a SQLite y abre un grafo nuevo (como tras
reiniciar el proceso) para preguntar algo que solo se responde con la memoria.

Uso::

    python demo.py
"""

from __future__ import annotations

import asyncio
import sys
from datetime import datetime
from pathlib import Path
from typing import Any

import openai
from langgraph.checkpoint.sqlite.aio import AsyncSqliteSaver
from pydantic import BaseModel, Field

from agente import abrir_agente, describir_error_de_api, preguntar
from config import ConfiguracionInvalidaError, FaltaVariableError, Settings
from traza import Turno, formatear_log

CARPETA = Path(__file__).resolve().parent / "trazas"
# La demo borra y recrea sus hilos: usa su propio archivo para no tocar las conversaciones de la CLI.
CHECKPOINT_DEMO = Path("checkpoints_demo.sqlite")


class Escenario(BaseModel):
    """Una pregunta y lo que su traza debe cumplir."""

    hilo: str
    pregunta: str
    demuestra: str
    recursion_limit: int | None = None
    min_llamadas: int = 0
    max_llamadas: int | None = None
    herramientas: list[str] = Field(default_factory=list, description="Deben usarse todas.")
    argumentos: dict[str, Any] = Field(default_factory=dict, description="Alguna llamada debe incluirlos.")
    con_error: bool = False
    pregunta_al_usuario: bool = False
    limite: bool = False
    contiene: list[str] = Field(default_factory=list, description="Textos que debe incluir la respuesta.")
    citas: list[int] = Field(default_factory=list, description="Pedidos que debe citar.")


class Verificacion(BaseModel):
    criterio: str
    ok: bool


class Resultado(BaseModel):
    demuestra: str
    turno: Turno
    verificaciones: list[Verificacion]


class Sesion(BaseModel):
    descripcion: str
    resultados: list[Resultado]


class Resumen(BaseModel):
    turnos: int
    llamadas_a_herramientas: int
    verificaciones_ok: int
    verificaciones_total: int


class Traza(BaseModel):
    generada: str
    modelo: str
    recursion_limit: int
    checkpointer: str
    resumen: Resumen
    sesiones: list[Sesion]


PACIFICO = "¿Qué productos compró Distribuidora Pacífico en su pedido más caro?"

PRIMERA_SESION: list[Escenario] = [
    Escenario(
        hilo="saludo",
        pregunta="Hola, ¿qué puedes hacer por mí?",
        demuestra="Autonomía: decide no usar herramientas",
        max_llamadas=0,
    ),
    Escenario(
        hilo="pedidos-102",
        pregunta="¿Cuántos pedidos tuvo el cliente 102 y cuál fue el total?",
        demuestra="Ejemplo de la consigna",
        min_llamadas=1,
        herramientas=["buscar_pedidos"],
        argumentos={"cliente_id": 102},
        citas=[5003, 5009, 5016],
        contiene=["14.500"],
    ),
    Escenario(
        hilo="pedidos-102",
        pregunta="¿Y el último?",
        demuestra="Memoria del hilo en una pregunta de seguimiento",
        min_llamadas=1,
        herramientas=["detalle_pedido"],
        citas=[5016],
        contiene=["Archivador"],
    ),
    Escenario(
        hilo="multipaso",
        pregunta=PACIFICO,
        demuestra="Ciclo de retorno: falla, reintenta y encadena 3 herramientas",
        min_llamadas=4,
        herramientas=["buscar_clientes", "buscar_pedidos", "detalle_pedido"],
        con_error=True,
        citas=[5006],
        contiene=["131.800", "Tóner"],
    ),
    Escenario(
        hilo="aclaracion",
        pregunta="¿Cuánto ha gastado Andes en total?",
        demuestra="Pide aclaración: dos clientes coinciden",
        max_llamadas=1,
        herramientas=["buscar_clientes"],
        pregunta_al_usuario=True,
    ),
    Escenario(
        hilo="aclaracion",
        pregunta="Comercial Los Andes",
        demuestra="Retoma la pregunta pendiente con la aclaración",
        herramientas=["buscar_pedidos"],
        argumentos={"cliente_id": 103},
        citas=[5004, 5017],
        contiene=["43.490"],
    ),
    Escenario(
        hilo="filtro",
        pregunta="¿Qué pedidos pendientes tiene Transportes Andes?",
        demuestra="Usa el argumento opcional estado",
        min_llamadas=2,
        argumentos={"estado": "pendiente"},
        citas=[5014],
        contiene=["94.590"],
    ),
    Escenario(
        hilo="inexistente",
        pregunta="¿Qué productos tenía el pedido 5099?",
        demuestra="Error sin solución: informa sin inventar",
        min_llamadas=1,
        con_error=True,
    ),
    Escenario(
        hilo="limite",
        pregunta=PACIFICO,
        recursion_limit=4,
        demuestra="recursion_limit=4 corta un razonamiento que necesita más pasos",
        limite=True,
    ),
    Escenario(
        hilo="limite",
        pregunta="Inténtalo de nuevo.",
        demuestra="El hilo cortado sigue usable y retoma la tarea con lo ya consultado",
        herramientas=["detalle_pedido"],
        citas=[5006],
        contiene=["131.800"],
    ),
]
TRAS_REAPERTURA: list[Escenario] = [
    Escenario(
        hilo="pedidos-102",
        pregunta="Recuérdame de qué cliente hablábamos y qué productos tenía ese último pedido.",
        demuestra="Persistencia: responde de memoria tras reabrir el SQLite",
        max_llamadas=0,
        citas=[5016],
        contiene=["Librería Central", "Archivador"],
    ),
]


def verificar(escenario: Escenario, turno: Turno) -> list[Verificacion]:
    """Comprueba la traza contra lo esperado. Siempre exige citas respaldadas."""
    acciones = [p for p in turno.pasos if p.tipo == "accion"]
    usadas = {p.herramienta for p in acciones}
    n = turno.llamadas_a_herramientas
    limite = "alcanzado" if escenario.limite else "no alcanzado"
    checks: list[tuple[str, bool]] = [
        ("citas respaldadas por la traza", not turno.citas_sin_respaldo),
        (f"límite de pasos {limite}", turno.limite_alcanzado == escenario.limite),
    ]
    if escenario.min_llamadas:
        checks.append((f">= {escenario.min_llamadas} llamadas ({n})", n >= escenario.min_llamadas))
    if escenario.max_llamadas is not None:
        checks.append((f"<= {escenario.max_llamadas} llamadas ({n})", n <= escenario.max_llamadas))
    checks += [(f"usa {h}", h in usadas) for h in escenario.herramientas]
    checks += [
        (f"llama con {k}={v!r}", any((p.argumentos or {}).get(k) == v for p in acciones))
        for k, v in escenario.argumentos.items()
    ]
    if escenario.con_error:
        checks.append(("recibe un error de herramienta", any(p.tipo == "error" for p in turno.pasos)))
    if escenario.pregunta_al_usuario:
        checks.append(("pregunta al usuario", "?" in turno.respuesta))
    checks += [(f"responde '{t}'", t in turno.respuesta) for t in escenario.contiene]
    checks += [(f"cita [pedido {c}]", c in turno.citas) for c in escenario.citas]
    return [Verificacion(criterio=c, ok=ok) for c, ok in checks]


def formatear_resultado(resultado: Resultado) -> str:
    marcas = " · ".join(("✓ " if v.ok else "✗ ") + v.criterio for v in resultado.verificaciones)
    return f"# {resultado.demuestra}\n{formatear_log(resultado.turno)}\n  Verificaciones: {marcas}"


async def borrar_hilos(settings: Settings, hilos: set[str]) -> None:
    """Empieza la demo con hilos vacíos para que la traza sea reproducible."""
    settings.checkpoint_db.parent.mkdir(parents=True, exist_ok=True)
    async with AsyncSqliteSaver.from_conn_string(str(settings.checkpoint_db)) as checkpointer:
        await checkpointer.setup()  # crea las tablas si el archivo es nuevo
        for hilo in hilos:
            await checkpointer.adelete_thread(hilo)


async def correr_sesion(settings: Settings, escenarios: list[Escenario], descripcion: str) -> Sesion:
    print(f"\n=== {descripcion} ===\n")
    resultados: list[Resultado] = []
    async with abrir_agente(settings) as grafo:
        for escenario in escenarios:
            limite = escenario.recursion_limit or settings.recursion_limit
            turno = await preguntar(grafo, escenario.pregunta, escenario.hilo, limite)
            resultado = Resultado(
                demuestra=escenario.demuestra, turno=turno, verificaciones=verificar(escenario, turno)
            )
            print(formatear_resultado(resultado), end="\n\n")
            resultados.append(resultado)
    return Sesion(descripcion=descripcion, resultados=resultados)


def resumir(sesiones: list[Sesion]) -> Resumen:
    resultados = [r for s in sesiones for r in s.resultados]
    verificaciones = [v for r in resultados for v in r.verificaciones]
    return Resumen(
        turnos=len(resultados),
        llamadas_a_herramientas=sum(r.turno.llamadas_a_herramientas for r in resultados),
        verificaciones_ok=sum(v.ok for v in verificaciones),
        verificaciones_total=len(verificaciones),
    )


def guardar(traza: Traza, carpeta: Path) -> None:
    """Escribe ``traza_demo.json`` (completo) y ``traza_demo.log`` (legible)."""
    carpeta.mkdir(parents=True, exist_ok=True)
    (carpeta / "traza_demo.json").write_text(traza.model_dump_json(indent=2) + "\n", encoding="utf-8")
    r = traza.resumen
    lineas = [
        f"# Traza ReAct · {traza.generada} · modelo {traza.modelo} · recursion_limit={traza.recursion_limit}"
        f" · {traza.checkpointer}",
        f"# {r.turnos} turnos · {r.llamadas_a_herramientas} llamadas a herramientas"
        f" · verificaciones {r.verificaciones_ok}/{r.verificaciones_total}",
    ]
    for sesion in traza.sesiones:
        lineas.append(f"\n=== {sesion.descripcion} ===\n")
        lineas.append("\n\n".join(formatear_resultado(res) for res in sesion.resultados))
    (carpeta / "traza_demo.log").write_text("\n".join(lineas) + "\n", encoding="utf-8")


async def main() -> int:
    try:
        settings = Settings.from_env(checkpoint_db=CHECKPOINT_DEMO)
        await borrar_hilos(settings, {e.hilo for e in PRIMERA_SESION + TRAS_REAPERTURA})
        sesiones = [
            await correr_sesion(settings, PRIMERA_SESION, "Primera apertura del checkpointer"),
            await correr_sesion(
                settings,
                TRAS_REAPERTURA,
                "Reapertura: grafo y conexión SQLite nuevos (como tras reiniciar), mismos thread_id",
            ),
        ]
    except (ConfiguracionInvalidaError, FaltaVariableError) as exc:
        print(exc, file=sys.stderr)
        return 1
    except openai.APIError as exc:
        print(describir_error_de_api(exc), file=sys.stderr)
        return 1

    traza = Traza(
        generada=datetime.now().isoformat(timespec="seconds"),
        modelo=settings.llm_model,
        recursion_limit=settings.recursion_limit,
        checkpointer=f"AsyncSqliteSaver ({settings.checkpoint_db})",
        resumen=resumir(sesiones),
        sesiones=sesiones,
    )
    guardar(traza, CARPETA)
    r = traza.resumen
    print(f"Verificaciones: {r.verificaciones_ok}/{r.verificaciones_total} · traza en {CARPETA}")
    return 0 if r.verificaciones_ok == r.verificaciones_total else 1


if __name__ == "__main__":
    sys.exit(asyncio.run(main()))
