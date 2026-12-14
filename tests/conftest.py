from __future__ import annotations

from pathlib import Path

import pytest

from base_datos import BaseDePedidos
from config import Settings


@pytest.fixture
def base() -> BaseDePedidos:
    """Base real de ``datos/tienda.json`` sin latencia simulada."""
    return BaseDePedidos.desde_json(latencia_s=0)


@pytest.fixture
def settings(tmp_path: Path) -> Settings:
    """Configuración con un SQLite temporal por test."""
    return Settings(checkpoint_db=tmp_path / "checkpoints.sqlite")
