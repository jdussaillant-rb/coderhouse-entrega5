from __future__ import annotations

import json

import pytest
from pydantic import ValidationError

from base_datos import RUTA_DATOS, BaseDePedidos, DatosTienda, ErrorDeConsulta, normalizar


def test_dataset_valido_y_coherente() -> None:
    datos = DatosTienda.model_validate(json.loads(RUTA_DATOS.read_text(encoding="utf-8")))
    assert len(datos.clientes) == 8
    assert len(datos.pedidos) == 20


def test_dataset_rechaza_pedido_de_cliente_inexistente() -> None:
    crudo = json.loads(RUTA_DATOS.read_text(encoding="utf-8"))
    crudo["pedidos"][0]["cliente_id"] = 999
    with pytest.raises(ValidationError, match="cliente inexistente"):
        DatosTienda.model_validate(crudo)


def test_dataset_rechaza_ids_repetidos() -> None:
    crudo = json.loads(RUTA_DATOS.read_text(encoding="utf-8"))
    crudo["pedidos"][1]["id"] = crudo["pedidos"][0]["id"]
    with pytest.raises(ValidationError, match="repetidos"):
        DatosTienda.model_validate(crudo)


def test_normalizar_quita_tildes_mayusculas_y_espacios() -> None:
    assert normalizar("  Librería   CENTRAL ") == "libreria central"


async def test_cliente_102_tiene_3_pedidos_por_14500(base: BaseDePedidos) -> None:
    resultado = await base.pedidos_de_cliente(102)
    assert resultado.cliente.nombre == "Librería Central"
    assert (resultado.cantidad, resultado.total, resultado.anulados) == (3, 14500, 0)
    assert [p.pedido_id for p in resultado.pedidos] == [5003, 5009, 5016]


async def test_total_excluye_anulados(base: BaseDePedidos) -> None:
    resultado = await base.pedidos_de_cliente(105)
    assert resultado.cantidad == 4
    assert resultado.anulados == 1
    assert resultado.total == 19250 + 131800 + 74970  # sin el 5019 anulado (37.450)


async def test_filtro_por_estado(base: BaseDePedidos) -> None:
    resultado = await base.pedidos_de_cliente(105, "pendiente")
    assert [p.pedido_id for p in resultado.pedidos] == [5012]
    assert resultado.filtro_estado == "pendiente"


async def test_pedidos_ordenados_por_fecha(base: BaseDePedidos) -> None:
    for cliente_id in range(101, 109):
        fechas = [p.fecha for p in (await base.pedidos_de_cliente(cliente_id)).pedidos]
        assert fechas == sorted(fechas)


async def test_cliente_inexistente_sugiere_buscar_clientes(base: BaseDePedidos) -> None:
    with pytest.raises(ErrorDeConsulta, match="buscar_clientes"):
        await base.pedidos_de_cliente(999)


async def test_buscar_clientes_ignora_tildes_y_mayusculas(base: BaseDePedidos) -> None:
    clientes = await base.buscar_clientes("LIBRERIA central")
    assert [c.id for c in clientes] == [102]


async def test_buscar_clientes_ambiguo_devuelve_todos(base: BaseDePedidos) -> None:
    clientes = await base.buscar_clientes("Andes")
    assert {c.id for c in clientes} == {103, 104}


async def test_buscar_clientes_sin_resultado_explica_como_reintentar(base: BaseDePedidos) -> None:
    with pytest.raises(ErrorDeConsulta, match="UNA sola palabra"):
        await base.buscar_clientes("Distribuidora Pacífico")
    assert [c.id for c in await base.buscar_clientes("Pacífico")] == [105]


async def test_buscar_clientes_exige_tres_letras(base: BaseDePedidos) -> None:
    with pytest.raises(ErrorDeConsulta, match="3 letras"):
        await base.buscar_clientes("ab")


async def test_detalle_pedido_calcula_subtotales(base: BaseDePedidos) -> None:
    detalle = await base.detalle_pedido(5006)
    assert detalle.cliente.id == 105
    assert [(i.producto, i.subtotal) for i in detalle.items] == [("Tóner HP 58A", 97800), ("Resma carta", 34000)]
    assert detalle.total == 131800


async def test_detalle_pedido_inexistente(base: BaseDePedidos) -> None:
    with pytest.raises(ErrorDeConsulta, match="buscar_pedidos"):
        await base.detalle_pedido(1234)


async def test_pedidos_traen_su_cita(base: BaseDePedidos) -> None:
    resultado = await base.pedidos_de_cliente(102)
    assert [p.cita for p in resultado.pedidos] == ["[pedido 5003]", "[pedido 5009]", "[pedido 5016]"]
    assert (await base.detalle_pedido(5016)).cita == "[pedido 5016]"
