"""Herramientas del agente (contrato con el LLM).

El modelo elige qué herramienta usar leyendo solo su nombre, su docstring y la
descripción de cada argumento (``parse_docstring=True`` las copia al esquema
JSON). Por eso cada docstring dice cuándo usarla, qué devuelve y qué hacer si
falla. Todas devuelven JSON; si la consulta no tiene resultado lanzan
``ErrorDeConsulta`` y el ``ToolNode`` le devuelve ese mensaje al modelo para que
corrija el siguiente intento.
"""

from __future__ import annotations

import json

from langchain_core.tools import BaseTool, tool
from pydantic import BaseModel

from base_datos import BaseDePedidos, Estado


def _json(modelo: BaseModel | list[BaseModel]) -> str:
    if isinstance(modelo, list):
        return json.dumps([m.model_dump() for m in modelo], ensure_ascii=False)
    return modelo.model_dump_json()


def crear_herramientas(base: BaseDePedidos) -> list[BaseTool]:
    """Herramientas ligadas a ``base`` (inyectable para testear con otra base)."""

    @tool(parse_docstring=True)
    async def buscar_clientes(texto: str) -> str:
        """Busca clientes de Papelera Austral por su nombre y devuelve su ID.

        Úsala SIEMPRE que el usuario nombre a un cliente por su nombre (no por su
        número): el resto de las herramientas necesita el ID numérico. La búsqueda
        no distingue mayúsculas ni tildes, pero el texto debe aparecer tal cual
        dentro del nombre. Devuelve una lista JSON de clientes
        (id, nombre, ciudad). Si devuelve más de un cliente y el usuario no dio
        más pistas, NO elijas uno: pregúntale a cuál se refiere. Si falla, el
        error dice cómo reintentar.

        Args:
            texto: Nombre o parte del nombre del cliente, por ejemplo "Librería Central" o "Roble". Mínimo 3 letras.
        """
        return _json(list(await base.buscar_clientes(texto)))

    @tool(parse_docstring=True)
    async def buscar_pedidos(cliente_id: int, estado: Estado | None = None) -> str:
        """Lista los pedidos de un cliente con su fecha, estado y monto, y los totaliza.

        Úsala para preguntas sobre cuántos pedidos tuvo un cliente, cuánto
        compró o gastó, cuál fue su primer, último o más caro pedido. Devuelve
        JSON con: cliente, cantidad de pedidos, total en CLP (suma de los pedidos
        listados SIN contar los anulados), cuántos están anulados y la lista de
        pedidos ordenada por fecha (el último de la lista es el más reciente);
        cada pedido trae su "cita" para la línea de fuentes.
        No trae los productos: para eso usa detalle_pedido con el pedido_id.

        Args:
            cliente_id: ID numérico del cliente (por ejemplo 102). Si solo conoces el nombre, obtén el ID con buscar_clientes.
            estado: Filtro opcional por estado del pedido: "pagado", "pendiente" o "anulado". Omítelo para traer todos.
        """
        return _json(await base.pedidos_de_cliente(cliente_id, estado))

    @tool(parse_docstring=True)
    async def detalle_pedido(pedido_id: int) -> str:
        """Muestra los productos de un pedido: cantidad, precio unitario y subtotal de cada uno.

        Úsala cuando pregunten qué se compró en un pedido concreto. Necesita el
        ID del pedido (cuatro dígitos, por ejemplo 5009), que se obtiene con
        buscar_pedidos; no lo inventes. Devuelve JSON con cliente, fecha,
        estado, items, total en CLP y la "cita" del pedido.

        Args:
            pedido_id: ID numérico del pedido, tal como aparece en el resultado de buscar_pedidos.
        """
        return _json(await base.detalle_pedido(pedido_id))

    return [buscar_clientes, buscar_pedidos, detalle_pedido]
