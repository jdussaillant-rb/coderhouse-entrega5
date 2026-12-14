"""Traza ReAct de cada turno: razonamiento -> acción -> observación -> respuesta.

``pasos_de_mensaje`` traduce los mensajes que emite el grafo a pasos legibles;
``Turno`` se guarda como JSON y ``formatear_log`` lo muestra como log.

Citas: el agente cita los pedidos que respaldan su respuesta como
``[pedido 5006]``. ``extraer_citas`` las lee y ``pedidos_observados`` reúne los
IDs que de verdad devolvieron las herramientas en el hilo; una cita que no está
ahí queda marcada en ``citas_sin_respaldo``. Esto comprueba que el pedido citado
fue consultado, no que cada cifra de la respuesta sea correcta (eso lo revisan
las verificaciones de ``demo.py`` contra montos conocidos).
"""

from __future__ import annotations

import json
import re
from collections.abc import Iterable
from typing import Any, Literal

from langchain_core.messages import AIMessage, BaseMessage, ToolMessage
from pydantic import BaseModel, Field

TipoPaso = Literal["razonamiento", "accion", "observacion", "error", "respuesta"]


class Paso(BaseModel):
    nodo: str
    tipo: TipoPaso
    contenido: str
    herramienta: str | None = None
    argumentos: dict[str, Any] | None = None


class Turno(BaseModel):
    thread_id: str
    pregunta: str
    pasos: list[Paso] = Field(default_factory=list)
    respuesta: str = ""
    llamadas_a_herramientas: int = 0
    limite_alcanzado: bool = False
    citas: list[int] = Field(default_factory=list, description="Pedidos citados como [pedido N].")
    citas_sin_respaldo: list[int] = Field(
        default_factory=list, description="Citas que no aparecen en ningún resultado de herramienta del hilo."
    )
    duracion_s: float = 0.0


# Solo "[pedido 5006]" o una lista de IDs "[pedidos 5003, 5009 y 5016]"; nada más dentro del corchete.
_CITA = re.compile(r"\[pedidos?\s+(\d+(?:\s*(?:,|\by\b|\be\b)\s*\d+)*)\]", re.IGNORECASE)
_PEDIDO_ID = re.compile(r'"pedido_id"\s*:\s*(\d+)')


def extraer_citas(respuesta: str) -> list[int]:
    """IDs citados como ``[pedido 5006]`` (o ``[pedidos 5003, 5009]``), sin repetir y en orden."""
    ids = (int(n) for grupo in _CITA.findall(respuesta) for n in re.findall(r"\d+", grupo))
    return list(dict.fromkeys(ids))


def pedidos_observados(mensajes: Iterable[BaseMessage]) -> set[int]:
    """IDs de pedido presentes en los resultados exitosos de herramientas."""
    return {
        int(n)
        for m in mensajes
        if isinstance(m, ToolMessage) and m.status != "error"
        for n in _PEDIDO_ID.findall(m.text)
    }


def _texto(mensaje: BaseMessage) -> str:
    """Texto plano del mensaje (algunos modelos devuelven listas de bloques)."""
    return mensaje.text.strip()


def pasos_de_mensaje(nodo: str, mensaje: BaseMessage) -> list[Paso]:
    """Convierte un mensaje nuevo del grafo en uno o más pasos de la traza."""
    if isinstance(mensaje, AIMessage):
        texto = _texto(mensaje)
        if not mensaje.tool_calls:
            return [Paso(nodo=nodo, tipo="respuesta", contenido=texto)]
        pasos = [Paso(nodo=nodo, tipo="razonamiento", contenido=texto)] if texto else []
        pasos += [
            Paso(
                nodo=nodo,
                tipo="accion",
                contenido=f"{llamada['name']}({_argumentos(llamada['args'])})",
                herramienta=llamada["name"],
                argumentos=llamada["args"],
            )
            for llamada in mensaje.tool_calls
        ]
        return pasos
    if isinstance(mensaje, ToolMessage):
        tipo: TipoPaso = "error" if mensaje.status == "error" else "observacion"
        return [Paso(nodo=nodo, tipo=tipo, contenido=_texto(mensaje), herramienta=mensaje.name)]
    return []


def _argumentos(args: dict[str, Any]) -> str:
    return ", ".join(f"{k}={json.dumps(v, ensure_ascii=False)}" for k, v in args.items())


_ETIQUETAS: dict[TipoPaso, str] = {
    "razonamiento": "El agente razona",
    "accion": "El agente decide usar la herramienta",
    "observacion": "La herramienta devuelve",
    "error": "La herramienta FALLA",
    "respuesta": "Respuesta",
}


def formatear_log(turno: Turno) -> str:
    """Traza en el formato de la consigna (una línea por paso)."""
    lineas = [f'[{turno.thread_id}] Usuario: "{turno.pregunta}"']
    for paso in turno.pasos:
        if paso.tipo == "respuesta":
            continue
        contenido = paso.contenido.replace("\n", "\n    ")
        lineas.append(f"  → {_ETIQUETAS[paso.tipo]}: {contenido}")
    if turno.llamadas_a_herramientas and not turno.limite_alcanzado:
        lineas.append("  → Sin más tool_calls: tools_condition → END")
    respuesta = turno.respuesta.replace("\n", "\n    ")
    lineas.append(f'  Respuesta: "{respuesta}"')
    if turno.citas:
        respaldadas = [str(c) for c in turno.citas if c not in turno.citas_sin_respaldo]
        estado = f"respaldadas por la traza: {', '.join(respaldadas) or '-'}"
        if turno.citas_sin_respaldo:
            estado += f" · SIN RESPALDO: {', '.join(map(str, turno.citas_sin_respaldo))}"
        lineas.append(f"  Citas: {estado}")
    extra = " · LÍMITE DE PASOS ALCANZADO" if turno.limite_alcanzado else ""
    lineas.append(f"  ({turno.llamadas_a_herramientas} llamada(s) a herramientas · {turno.duracion_s:.1f} s{extra})")
    return "\n".join(linea.rstrip() for linea in "\n".join(lineas).splitlines())
