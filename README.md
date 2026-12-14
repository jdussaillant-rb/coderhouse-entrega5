# Pre-entrega 5: Agente de razonamiento cíclico con memoria persistente

Agente ReAct hecho con **LangGraph** que responde preguntas sobre clientes y pedidos de *Papelera Austral*, una distribuidora **ficticia** ([`datos/tienda.json`](datos/tienda.json): 8 clientes, 20 pedidos en CLP). El LLM (`gpt-4o-mini` con `bind_tools`) decide solo qué herramienta usar. Si una herramienta falla, reintenta o pide una aclaración. Recuerda cada conversación por `thread_id` gracias a un checkpointer SQLite.

```
START ─► agente ──tools_condition──► herramientas (ToolNode) ─┐
           ▲  └── sin tool_calls ──► END                      │
           └──────────────────────────────────────────────────┘
estado: EstadoAgente(MessagesState) · checkpointer: AsyncSqliteSaver(checkpoints.sqlite) · recursion_limit=10
```

## Levantar el entorno

Requisitos: Python 3.12 y una API key de OpenAI.

```bash
python3.12 -m venv .venv && source .venv/bin/activate
pip install -r requirements-dev.txt
cp .env.example .env                 # completar OPENAI_API_KEY
python demo.py                       # escenarios de prueba -> trazas/traza_demo.json y .log
python agente.py "¿Cuántos pedidos tuvo el cliente 102 y cuál fue el total?" --thread mi-sesion
python agente.py --thread mi-sesion  # conversación; el mismo thread_id recuerda lo anterior
pytest -q && mypy                    # 45 tests sin red ni API key · tipado strict
```

## Cómo cumple la consigna

| Criterio | Implementación |
|---|---|
| Herramientas `@tool` | [`herramientas.py`](herramientas.py): `buscar_clientes`, `buscar_pedidos` y `detalle_pedido`, todas async. Con `parse_docstring=True`, el docstring (cuándo usarla, qué devuelve, qué hacer si falla) y la descripción de cada argumento llegan al esquema que ve el modelo. |
| Autonomía | No hay `if/else` sobre la pregunta: `tools_condition` enruta según si el `AIMessage` trae `tool_calls`. |
| Ciclo de retorno | Si la consulta no tiene resultado, la base lanza `ErrorDeConsulta` (una `ToolException`) con una pista para corregir el intento. El `ToolNode` la devuelve al modelo como `ToolMessage(status="error")`, igual que los argumentos inválidos. El prompt le pide reintentar y, si sigue sin resultado o hay varios clientes posibles, preguntar al usuario. |
| Estado y reducers | `EstadoAgente` hereda de `MessagesState` (reducer `add_messages`) y suma `herramientas_usadas` con `operator.add`. Cada nodo devuelve solo lo nuevo. |
| Persistencia | `AsyncSqliteSaver`, la versión asíncrona de `SqliteSaver` del mismo paquete `langgraph-checkpoint-sqlite`. El hilo sobrevive al cierre de la conexión y a un proceso nuevo. |
| `recursion_limit` | 10 pasos por pregunta (`AGENTE_RECURSION_LIMIT`). Si se alcanza, se responden las llamadas pendientes como canceladas y el hilo queda usable para el siguiente turno. |
| Estado sucio | Antes de llamar al modelo, `trim_messages` envía solo los últimos ~3000 tokens, siempre desde una pregunta del usuario para no dejar `ToolMessage` huérfanos. El checkpoint guarda el historial completo. |
| Código limpio | Python 3.12 (`type Grafo = ...`), `asyncio` de punta a punta, `mypy --strict` sin errores y configuración validada con Pydantic desde `.env`. |

Las respuestas citan los IDs de pedido que las respaldan (por ejemplo, "pedido 5006"). Así cada cifra se puede verificar contra la traza.

## Traza de ejemplo

[`trazas/traza_demo.log`](trazas/traza_demo.log) y [`trazas/traza_demo.json`](trazas/traza_demo.json) son la salida real de `python demo.py`. Incluyen la pregunta de la consigna, el seguimiento "¿Y el último?", la aclaración de "Andes" (dos clientes coinciden) y una pregunta hecha tras reabrir el SQLite, que el agente responde de memoria sin herramientas. El escenario multipaso (observaciones JSON abreviadas):

```
[multipaso] Usuario: "¿Qué productos compró Distribuidora Pacífico en su pedido más caro?"
  → El agente decide usar la herramienta: buscar_clientes(texto="Distribuidora Pacífico")
  → La herramienta FALLA: ERROR: No hay clientes cuyo nombre contenga 'Distribuidora Pacífico'. ... reintenta con UNA sola palabra distintiva del nombre ...
  → El agente decide usar la herramienta: buscar_clientes(texto="Pacífico")
  → La herramienta devuelve: [{"id": 105, "nombre": "Distribuidora del Pacífico Ltda.", ...}]
  → El agente decide usar la herramienta: buscar_pedidos(cliente_id=105)
  → La herramienta devuelve: {..., "cantidad":4, "total":226020, "anulados":1, "pedidos":[..., {"pedido_id":5006, "total":131800}, ...]}
  → El agente decide usar la herramienta: detalle_pedido(pedido_id=5006)
  → La herramienta devuelve: {"pedido_id":5006, "items":[{"producto":"Tóner HP 58A","cantidad":2,...}, {"producto":"Resma carta","cantidad":20,...}], "total":131800}
  Respuesta: "Distribuidora del Pacífico Ltda. realizó su pedido más caro el 18 de febrero de 2026, con un total de $131.800 (pedido 5006). [...]
    - 2 Tóner HP 58A a $48.900 cada uno (subtotal $97.800)
    - 20 Resmas carta a $1.700 cada una (subtotal $34.000)"
  (4 llamada(s) a herramientas · 6.6 s)
```

## Estructura

| Archivo | Qué hace |
|---|---|
| [`agente.py`](agente.py) | `EstadoAgente`, `construir_grafo`, `abrir_agente` (checkpointer), `preguntar` (un turno con su traza) y la CLI |
| [`herramientas.py`](herramientas.py) | Las tres herramientas `@tool` |
| [`base_datos.py`](base_datos.py) | Base de pedidos simulada (async, con latencia) y `ErrorDeConsulta` |
| [`traza.py`](traza.py) | Pasos ReAct (razonamiento, acción, observación, respuesta) en JSON y log |
| [`demo.py`](demo.py) | Prueba de ejecución con el LLM real que genera `trazas/` |
| [`config.py`](config.py) | `Settings` desde `.env`: modelo, ruta del SQLite, `recursion_limit` y tope del historial |
| [`tests/`](tests) | pytest con un modelo guionado: ciclo multipaso, reintento tras error, aclaración, persistencia al reabrir el SQLite, corte por `recursion_limit` y recorte del historial |
