from __future__ import annotations

import json

from typing import Any

import pytest
from langchain_core.tools import BaseTool
from langchain_core.utils.function_calling import convert_to_openai_tool

from base_datos import BaseDePedidos, ErrorDeConsulta
from herramientas import crear_herramientas


@pytest.fixture
def herramientas(base: BaseDePedidos) -> dict[str, BaseTool]:
    return {h.name: h for h in crear_herramientas(base)}


def _parametros(herramienta: BaseTool) -> dict[str, Any]:
    """Esquema JSON de los argumentos, tal como lo recibe el modelo de OpenAI."""
    parametros: dict[str, Any] = convert_to_openai_tool(herramienta)["function"]["parameters"]
    return parametros


def test_nombres(herramientas: dict[str, BaseTool]) -> None:
    assert set(herramientas) == {"buscar_clientes", "buscar_pedidos", "detalle_pedido"}


def test_docstrings_descriptivas_y_argumentos_documentados(herramientas: dict[str, BaseTool]) -> None:
    for herramienta in herramientas.values():
        assert len(herramienta.description) > 200, herramienta.name
        assert "Úsala" in herramienta.description
        for nombre, propiedad in _parametros(herramienta)["properties"].items():
            assert propiedad.get("description"), f"{herramienta.name}.{nombre} sin descripción"


def test_estado_es_un_enum_en_el_esquema(herramientas: dict[str, BaseTool]) -> None:
    esquema = json.dumps(_parametros(herramientas["buscar_pedidos"]))
    for estado in ("pagado", "pendiente", "anulado"):
        assert f'"{estado}"' in esquema


async def test_buscar_pedidos_devuelve_json(herramientas: dict[str, BaseTool]) -> None:
    salida = json.loads(await herramientas["buscar_pedidos"].ainvoke({"cliente_id": 102}))
    assert salida["cantidad"] == 3
    assert salida["total"] == 14500


async def test_buscar_clientes_devuelve_lista_json(herramientas: dict[str, BaseTool]) -> None:
    salida = json.loads(await herramientas["buscar_clientes"].ainvoke({"texto": "roble"}))
    assert salida == [{"id": 101, "nombre": "Ferretería El Roble", "ciudad": "Temuco"}]


async def test_detalle_pedido_devuelve_items(herramientas: dict[str, BaseTool]) -> None:
    salida = json.loads(await herramientas["detalle_pedido"].ainvoke({"pedido_id": 5016}))
    assert [i["producto"] for i in salida["items"]] == ["Archivador lomo ancho", "Destacador"]


async def test_error_de_consulta_se_propaga_para_el_tool_node(herramientas: dict[str, BaseTool]) -> None:
    with pytest.raises(ErrorDeConsulta):
        await herramientas["detalle_pedido"].ainvoke({"pedido_id": 1})
