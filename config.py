"""Configuración del agente, validada con Pydantic.

Todo sale de variables de entorno (o de un ``.env``): la API key nunca queda en
el código. ``Settings`` valida al cargar, así que un ``AGENTE_RECURSION_LIMIT``
fuera de rango falla al arrancar con el nombre de la variable en el mensaje.
"""

from __future__ import annotations

import os
from pathlib import Path
from typing import Any

from dotenv import load_dotenv
from langchain_core.language_models import BaseChatModel
from pydantic import BaseModel, ConfigDict, Field, ValidationError

# Variable de entorno -> campo de Settings.
VARIABLES_DE_ENTORNO: dict[str, str] = {
    "LLM_MODEL": "llm_model",
    "LLM_TEMPERATURE": "llm_temperature",
    "LLM_TIMEOUT": "llm_timeout",
    "AGENTE_CHECKPOINT_DB": "checkpoint_db",
    "AGENTE_RECURSION_LIMIT": "recursion_limit",
    "AGENTE_MAX_TOKENS_HISTORIAL": "max_tokens_historial",
}


class ConfiguracionInvalidaError(ValueError):
    """Alguna variable de entorno tiene un valor no permitido."""


class FaltaVariableError(RuntimeError):
    """Falta una variable obligatoria (por ejemplo, la API key)."""


class Settings(BaseModel):
    """Parámetros del agente. Inmutable una vez creado."""

    model_config = ConfigDict(frozen=True, extra="forbid", str_strip_whitespace=True)

    llm_model: str = Field(default="gpt-4o-mini", min_length=1)
    llm_temperature: float = Field(default=0.0, ge=0.0, le=2.0)
    llm_timeout: float = Field(default=30.0, gt=0)
    checkpoint_db: Path = Path("checkpoints.sqlite")
    # Cada vuelta del ciclo ReAct consume 2 pasos (agente + herramientas). El peor
    # caso que permite el prompt es buscar_clientes + 2 reintentos + buscar_pedidos
    # + detalle_pedido = 5 vueltas + la respuesta = 11 pasos; 12 deja ese margen y
    # corta cualquier bucle antes de gastar más.
    recursion_limit: int = Field(default=12, ge=3, le=50)
    # Tope aproximado de tokens del historial que se envía al modelo en cada paso.
    max_tokens_historial: int = Field(default=3000, ge=500, le=100_000)

    @classmethod
    def from_env(cls, **overrides: Any) -> Settings:
        """Crea la configuración desde el entorno; ``overrides`` tiene prioridad.

        Las variables vacías se ignoran (se usa el default).
        """
        load_dotenv()
        valores: dict[str, Any] = {}
        for variable, campo in VARIABLES_DE_ENTORNO.items():
            valor = os.getenv(variable)
            if valor is not None and valor.strip():
                valores[campo] = valor.strip()
        valores.update({k: v for k, v in overrides.items() if v is not None})
        try:
            return cls(**valores)
        except ValidationError as exc:
            errores = "; ".join(
                f"{_nombre_variable(str(e['loc'][0])) if e['loc'] else 'config'}: {e['msg']}"
                for e in exc.errors()
            )
            raise ConfiguracionInvalidaError("Configuración inválida -> " + errores) from exc


def _nombre_variable(campo: str) -> str:
    """Traduce un campo de Settings a su variable de entorno, para errores legibles."""
    for variable, nombre in VARIABLES_DE_ENTORNO.items():
        if nombre == campo:
            return variable
    return campo


def exigir_variable(nombre: str) -> str:
    """Devuelve la variable de entorno ``nombre`` o falla con un mensaje claro."""
    load_dotenv()
    valor = os.getenv(nombre, "").strip()
    if not valor:
        raise FaltaVariableError(f"Falta {nombre} en el entorno o en .env (ver .env.example).")
    return valor


def crear_llm(settings: Settings) -> BaseChatModel:
    """Modelo de chat de OpenAI. Las herramientas se le vinculan en ``agente.py``."""
    from langchain_openai import ChatOpenAI

    exigir_variable("OPENAI_API_KEY")
    return ChatOpenAI(
        model=settings.llm_model,
        temperature=settings.llm_temperature,
        timeout=settings.llm_timeout,
        max_retries=2,
    )
