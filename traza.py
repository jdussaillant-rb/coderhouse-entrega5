"""Traza ReAct de cada turno: razonamiento -> acción -> observación -> respuesta.

``pasos_de_mensaje`` traduce los mensajes que emite el grafo a pasos legibles;
``Turno`` se guarda como JSON y ``formatear_log`` lo muestra como log.
"""

from __future__ import annotations

import json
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
    duracion_s: float = 0.0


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
    respuesta = turno.respuesta.replace("\n", "\n    ")
    lineas.append(f'  Respuesta: "{respuesta}"')
    extra = " · LÍMITE DE PASOS ALCANZADO" if turno.limite_alcanzado else ""
    lineas.append(f"  ({turno.llamadas_a_herramientas} llamada(s) a herramientas · {turno.duracion_s:.1f} s{extra})")
    return "\n".join(linea.rstrip() for linea in "\n".join(lineas).splitlines())
