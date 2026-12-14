# Pre-entrega 5: Agente de razonamiento cíclico con memoria persistente

Agente ReAct hecho con **LangGraph** que responde preguntas sobre clientes y pedidos de *Papelera Austral*, una distribuidora **ficticia** ([`datos/tienda.json`](datos/tienda.json): 8 clientes, 20 pedidos en CLP). El LLM (`gpt-4o-mini` con `bind_tools`) decide solo qué herramienta usar. Si una herramienta falla, reintenta o pide una aclaración. Recuerda cada conversación por `thread_id` gracias a un checkpointer SQLite.

```
START ─► agente ──tools_condition──► herramientas (ToolNode) ─┐
           ▲  └── sin tool_calls ──► END                      │
           └──────────────────────────────────────────────────┘
estado: EstadoAgente(MessagesState) · checkpointer: AsyncSqliteSaver(checkpoints.sqlite) · recursion_limit=12
```

## Levantar el entorno

Requisitos: Python 3.12 y una API key de OpenAI. `requirements.txt` trae las dependencias de ejecución; `requirements-dev.txt` las incluye y suma las de testeo (`pytest`, `pytest-asyncio`, `mypy`).

```bash
python3.12 -m venv .venv && source .venv/bin/activate
pip install -r requirements-dev.txt
cp .env.example .env                 # completar OPENAI_API_KEY; el resto tiene defaults válidos
python demo.py                       # escenarios verificados -> trazas/traza_demo.json y .log
python agente.py "¿Cuántos pedidos tuvo el cliente 102 y cuál fue el total?" --thread mi-sesion
python agente.py --thread mi-sesion  # conversación; el mismo thread_id recuerda lo anterior
pytest -q && mypy                    # 65 tests sin red ni API key · tipado strict
```

## Cómo cumple la consigna

| Criterio | Implementación |
|---|---|
| Herramientas `@tool` | [`herramientas.py`](herramientas.py): `buscar_clientes`, `buscar_pedidos` y `detalle_pedido`, todas async. Con `parse_docstring=True`, el docstring (cuándo usarla, qué devuelve, qué hacer si falla) y la descripción de cada argumento llegan al esquema que ve el modelo. |
| Autonomía | No hay `if/else` sobre la pregunta: `tools_condition` enruta según si el `AIMessage` trae `tool_calls`. Ante un saludo, el agente decide no usar herramientas. |
| Ciclo de retorno | Si la consulta no tiene resultado, la base lanza `ErrorDeConsulta` (una `ToolException`) con una pista para corregir el intento. El `ToolNode` la devuelve al modelo como `ToolMessage(status="error")`, igual que los argumentos inválidos. El prompt le pide reintentar y, si sigue sin resultado o hay varios clientes posibles, preguntar al usuario. |
| Estado y reducers | `EstadoAgente` hereda de `MessagesState` (reducer `add_messages`) y suma `herramientas_usadas` con `operator.add`. Cada nodo devuelve solo lo nuevo. |
| Persistencia | `AsyncSqliteSaver`, la versión asíncrona de `SqliteSaver` del mismo paquete `langgraph-checkpoint-sqlite`. El hilo sobrevive al cierre de la conexión y a un proceso nuevo. Si un turno se corta a mitad (Ctrl-C, excepción), el siguiente cierra las llamadas que quedaron sin respuesta: si no, la API rechazaría el hilo para siempre. |
| `recursion_limit` | 12 pasos por pregunta (`AGENTE_RECURSION_LIMIT`). Cada vuelta herramienta + modelo usa 2, y el peor caso que permite el prompt (dos reintentos, pedidos y detalle) usa 11. Si se alcanza, se responden las llamadas pendientes como canceladas y el hilo queda usable: "Inténtalo de nuevo" retoma con lo ya consultado. |
| Estado sucio | Antes de llamar al modelo, `trim_messages` envía solo los últimos ~3000 tokens, siempre desde una pregunta del usuario para no dejar `ToolMessage` huérfanos. El checkpoint guarda el historial completo. |
| Código limpio | Python 3.12 (`type Grafo = ...`), `asyncio` de punta a punta, `mypy --strict` sin errores, configuración validada con Pydantic desde `.env`, y errores de OpenAI (clave inválida, sin red) informados sin traceback. |

**Citas verificables:** cada pedido que devuelven las herramientas trae su `cita` (`[pedido 5006]`) y el agente cierra sus respuestas con una línea `Fuentes:`. [`traza.py`](traza.py) comprueba que cada pedido citado aparezca en algún resultado de herramienta del hilo; si el modelo citara un pedido que nunca consultó, queda marcado en `citas_sin_respaldo`. Eso no prueba que cada cifra sea correcta: eso lo revisan las verificaciones de la demo contra montos conocidos.

## Prueba de ejecución y traza

[`demo.py`](demo.py) corre 11 turnos en 7 hilos con el LLM real, en su propio `checkpoints_demo.sqlite`. Cada escenario declara qué criterio demuestra y qué debe cumplir su traza: cuántas herramientas usa, con qué argumentos, si recibe un error, qué montos dice y qué pedidos cita. Los escenarios cubren:

- el ejemplo de la consigna y "¿Y el último?";
- error, reintento y tres herramientas encadenadas;
- aclaración ante "Andes", que coincide con dos clientes;
- filtro por estado y pedido inexistente;
- corte con `recursion_limit=4` y reintento;
- una pregunta respondida de memoria tras reabrir el SQLite.

Resultado en 3 corridas seguidas: **63/63 verificaciones en cada una**. [`trazas/traza_demo.log`](trazas/traza_demo.log) y [`trazas/traza_demo.json`](trazas/traza_demo.json) son la salida de la última. El escenario de varios pasos (observaciones abreviadas):

```
[multipaso] Usuario: "¿Qué productos compró Distribuidora Pacífico en su pedido más caro?"
  → El agente decide usar la herramienta: buscar_clientes(texto="Distribuidora Pacífico")
  → La herramienta FALLA: ERROR: No hay clientes cuyo nombre contenga 'Distribuidora Pacífico'. [...] reintenta con UNA sola palabra [...]
  → El agente decide usar la herramienta: buscar_clientes(texto="Pacífico")
  → La herramienta devuelve: [{"id": 105, "nombre": "Distribuidora del Pacífico Ltda.", "ciudad": "Valparaíso"}]
  → El agente decide usar la herramienta: buscar_pedidos(cliente_id=105)
  → La herramienta devuelve: {..., "cantidad":4, "pedidos":[..., {"pedido_id":5006, "total":131800, "cita":"[pedido 5006]"}, ...]}
  → El agente decide usar la herramienta: detalle_pedido(pedido_id=5006)
  → La herramienta devuelve: {"pedido_id":5006, "items":[{"producto":"Tóner HP 58A", "cantidad":2, ...}, ...], "total":131800}
  → Sin más tool_calls: tools_condition → END
  Respuesta: "Distribuidora del Pacífico Ltda. realizó su pedido más caro el 18 de febrero de 2026, con un total de $131.800. [...]
    - 2 Tóner HP 58A a $48.900 cada uno (subtotal $97.800)
    - 20 Resmas carta a $1.700 cada una (subtotal $34.000)
    Fuentes: [pedido 5006]"
  Citas: respaldadas por la traza: 5006
  (4 llamada(s) a herramientas · 6.6 s)
```

## Extender

- **Otra herramienta:** agrega la consulta a `BaseDePedidos` (que lance `ErrorDeConsulta` con una pista si no hay resultado), defínela con `@tool(parse_docstring=True)` dentro de `crear_herramientas` y documenta cuándo usarla y cada argumento. El grafo no cambia: `ToolNode` y `bind_tools` reciben la lista completa. `tests/test_herramientas.py` exige docstring y descripciones de argumentos.
- **Otro LLM:** `crear_llm` en [`config.py`](config.py) es el único punto que crea el modelo. Sirve cualquier `BaseChatModel` con tool calling (por ejemplo, `ChatAnthropic` de `langchain-anthropic`). Hay que agregar su paquete a `requirements.txt` y su clave a `.env.example`.

## Limitaciones

- El LLM no es determinista: la cantidad de llamadas varía entre corridas (por ejemplo, "¿Y el último?" a veces vuelve a listar los pedidos antes del detalle). Por eso las verificaciones piden mínimos y máximos, no una secuencia exacta.
- Hubo que ajustar el prompt con la demo: en la primera versión `gpt-4o-mini` se rendía al primer error en vez de reintentar, y solo citaba de forma consistente cuando los datos traían la `cita` lista para copiar.
- El recorte del historial acota lo que ve el modelo, pero no el estado: el checkpoint guarda cada mensaje y crece con la conversación. Los mensajes viejos se descartan en vez de resumirse, así que en un hilo muy largo el modelo pierde su detalle. Para producción convendría resumirlos y borrarlos del estado con `RemoveMessage`.

## Estructura

| Archivo | Qué hace |
|---|---|
| [`agente.py`](agente.py) | `EstadoAgente`, `construir_grafo`, `abrir_agente` (checkpointer), `preguntar` (un turno con su traza) y la CLI |
| [`herramientas.py`](herramientas.py) · [`base_datos.py`](base_datos.py) | Las tres herramientas `@tool` y la base simulada (async, con latencia y `ErrorDeConsulta`) |
| [`traza.py`](traza.py) | Pasos ReAct (razonamiento, acción, observación, error, respuesta) y validación de citas |
| [`demo.py`](demo.py) | Escenarios con el LLM real, verificaciones automáticas y escritura de `trazas/` |
| [`config.py`](config.py) | `Settings` desde `.env`: modelo, ruta del SQLite, `recursion_limit` y tope del historial |
| [`tests/`](tests) | Modelo guionado: ciclo multipaso, reintento, aclaración, persistencia al reabrir el SQLite, corte por `recursion_limit`, recorte del historial, citas, CLI y `.env.example` |
