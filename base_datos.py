"""Base de pedidos simulada de Papelera Austral (distribuidora ficticia).

Los datos viven en ``datos/tienda.json`` y se validan con Pydantic al cargar.
Las consultas son asíncronas y esperan unos milisegundos para simular la
latencia de una base real. Cuando una consulta no puede responderse se lanza
``ErrorDeConsulta`` con un mensaje pensado para el LLM: dice qué falló y cómo
corregir el siguiente intento.
"""

from __future__ import annotations

import asyncio
import json
import unicodedata
from collections import Counter
from pathlib import Path
from typing import Literal

from langchain_core.tools import ToolException
from pydantic import BaseModel, ConfigDict, Field, computed_field, model_validator

RUTA_DATOS = Path(__file__).resolve().parent / "datos" / "tienda.json"

Estado = Literal["pagado", "pendiente", "anulado"]


class ErrorDeConsulta(ToolException):
    """La consulta no tiene resultado; el mensaje explica cómo reintentar."""


class Cliente(BaseModel):
    model_config = ConfigDict(frozen=True)

    id: int
    nombre: str
    ciudad: str


class Item(BaseModel):
    model_config = ConfigDict(frozen=True)

    producto: str
    cantidad: int = Field(gt=0)
    precio_unitario: int = Field(gt=0, description="CLP")

    @computed_field  # type: ignore[prop-decorator]
    @property
    def subtotal(self) -> int:
        return self.cantidad * self.precio_unitario


class Pedido(BaseModel):
    model_config = ConfigDict(frozen=True)

    id: int
    cliente_id: int
    fecha: str = Field(pattern=r"^\d{4}-\d{2}-\d{2}$")
    estado: Estado
    items: tuple[Item, ...] = Field(min_length=1)

    @computed_field  # type: ignore[prop-decorator]
    @property
    def total(self) -> int:
        return sum(item.subtotal for item in self.items)


class DatosTienda(BaseModel):
    clientes: tuple[Cliente, ...]
    pedidos: tuple[Pedido, ...]

    @model_validator(mode="after")
    def _integridad(self) -> DatosTienda:
        for nombre, ids in (("cliente", [c.id for c in self.clientes]), ("pedido", [p.id for p in self.pedidos])):
            repetidos = [i for i, n in Counter(ids).items() if n > 1]
            if repetidos:
                raise ValueError(f"IDs de {nombre} repetidos: {repetidos}")
        clientes = {c.id for c in self.clientes}
        huerfanos = [p.id for p in self.pedidos if p.cliente_id not in clientes]
        if huerfanos:
            raise ValueError(f"pedidos con cliente inexistente: {huerfanos}")
        return self


def formato_cita(pedido_id: int) -> str:
    """Cita lista para copiar en la respuesta; ``traza.extraer_citas`` la reconoce."""
    return f"[pedido {pedido_id}]"


class ResumenPedido(BaseModel):
    pedido_id: int
    fecha: str
    estado: Estado
    total: int

    @computed_field  # type: ignore[prop-decorator]
    @property
    def cita(self) -> str:
        return formato_cita(self.pedido_id)


class ResultadoPedidos(BaseModel):
    cliente: Cliente
    filtro_estado: Estado | None
    cantidad: int
    total: int = Field(description="Suma de los pedidos listados, sin contar los anulados.")
    anulados: int
    pedidos: list[ResumenPedido] = Field(description="Ordenados por fecha, del más antiguo al más reciente.")


class DetallePedido(BaseModel):
    pedido_id: int
    cliente: Cliente
    fecha: str
    estado: Estado
    items: list[Item]
    total: int

    @computed_field  # type: ignore[prop-decorator]
    @property
    def cita(self) -> str:
        return formato_cita(self.pedido_id)


def normalizar(texto: str) -> str:
    """Minúsculas y sin tildes, para comparar nombres como lo haría un ``LIKE`` tolerante."""
    plano = unicodedata.normalize("NFKD", texto.casefold()).encode("ascii", "ignore").decode()
    return " ".join(plano.split())


class BaseDePedidos:
    """Acceso de solo lectura a clientes y pedidos."""

    def __init__(self, datos: DatosTienda, latencia_s: float = 0.05) -> None:
        self._clientes = {c.id: c for c in datos.clientes}
        self._pedidos = {p.id: p for p in datos.pedidos}
        self._latencia_s = latencia_s

    @classmethod
    def desde_json(cls, ruta: Path = RUTA_DATOS, latencia_s: float = 0.05) -> BaseDePedidos:
        datos = DatosTienda.model_validate(json.loads(ruta.read_text(encoding="utf-8")))
        return cls(datos, latencia_s)

    async def _simular_latencia(self) -> None:
        if self._latencia_s > 0:
            await asyncio.sleep(self._latencia_s)

    async def buscar_clientes(self, texto: str) -> list[Cliente]:
        """Clientes cuyo nombre contiene ``texto`` (sin distinguir mayúsculas ni tildes)."""
        await self._simular_latencia()
        buscado = normalizar(texto)
        if len(buscado) < 3:
            raise ErrorDeConsulta("El texto de búsqueda debe tener al menos 3 letras.")
        encontrados = [c for c in self._clientes.values() if buscado in normalizar(c.nombre)]
        if not encontrados:
            raise ErrorDeConsulta(
                f"No hay clientes cuyo nombre contenga '{texto}'. La búsqueda exige que el texto "
                "aparezca tal cual dentro del nombre: reintenta con UNA sola palabra distintiva "
                "del nombre (sin artículos ni 'SpA'/'Ltda.'). Si tampoco aparece, pide al usuario "
                "el nombre exacto o el ID del cliente."
            )
        return encontrados

    def _cliente(self, cliente_id: int) -> Cliente:
        cliente = self._clientes.get(cliente_id)
        if cliente is None:
            raise ErrorDeConsulta(
                f"El cliente {cliente_id} no existe. Si conoces su nombre, usa buscar_clientes "
                "para obtener el ID correcto; si no, pide el ID al usuario."
            )
        return cliente

    async def pedidos_de_cliente(self, cliente_id: int, estado: Estado | None = None) -> ResultadoPedidos:
        """Pedidos de un cliente, opcionalmente filtrados por estado."""
        await self._simular_latencia()
        cliente = self._cliente(cliente_id)
        pedidos = sorted(
            (p for p in self._pedidos.values() if p.cliente_id == cliente_id and (estado is None or p.estado == estado)),
            key=lambda p: (p.fecha, p.id),
        )
        return ResultadoPedidos(
            cliente=cliente,
            filtro_estado=estado,
            cantidad=len(pedidos),
            total=sum(p.total for p in pedidos if p.estado != "anulado"),
            anulados=sum(1 for p in pedidos if p.estado == "anulado"),
            pedidos=[ResumenPedido(pedido_id=p.id, fecha=p.fecha, estado=p.estado, total=p.total) for p in pedidos],
        )

    async def detalle_pedido(self, pedido_id: int) -> DetallePedido:
        """Productos, cantidades y precios de un pedido."""
        await self._simular_latencia()
        pedido = self._pedidos.get(pedido_id)
        if pedido is None:
            raise ErrorDeConsulta(
                f"El pedido {pedido_id} no existe. Los IDs de pedido se obtienen con buscar_pedidos; "
                "consulta primero los pedidos del cliente y usa uno de esos IDs."
            )
        return DetallePedido(
            pedido_id=pedido.id,
            cliente=self._clientes[pedido.cliente_id],
            fecha=pedido.fecha,
            estado=pedido.estado,
            items=list(pedido.items),
            total=pedido.total,
        )
