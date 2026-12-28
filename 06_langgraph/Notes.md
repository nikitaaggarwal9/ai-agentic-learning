# LangGraph revision notes

LangGraph connects functions into a workflow. Nodes read shared state and return updates; edges decide what runs next.

## 01 — Basic graph

| Code | Purpose |
| --- | --- |
| `TypedDict` | Describes dictionary keys and types; does not validate values at runtime. |
| `StateGraph(State)` | Creates a graph builder with a state schema. |
| `add_node(name, function)` | Registers a function under a node name. |
| `add_edge()` | Defines the next step. |
| `START`, `END` | Mark graph entry and completion. |
| `compile()` | Creates an executable graph. |
| `invoke()` | Runs it with initial state and returns the result. |

Flow: `START → add five → multiply by two → END`.
Example: `10 → 15 → 30`. Nodes return state updates, not necessarily the entire state.

## 02 — State reducers

- A reducer defines how an update combines with the existing value.
- Without a reducer, `score` is replaced: `0 → 10 → 20`.
- `Annotated[list[str], operator.add]` concatenates the log lists, keeping both nodes' entries.
- Here, `operator.add` combines logs; it does not add scores.

## 03 — Conditional edges

- `classify()` updates the category; `route_query()` reads it and returns a routing label.
- `add_conditional_edges()` maps that label to a destination node.
- Flow: `START → classify → billing OR technical → END`.
- This lesson uses a keyword rule: `payment` means billing; everything else means technical. A refund query without that keyword goes to technical.

## 04 — LLM routing

- The model interprets the query and returns a category using a Pydantic schema.
- `NotRequired` marks state keys that may be absent initially.
- `with_structured_output()` prepares the classifier; `invoke()` makes the model request.
- The node returns the category as a state update; conditional edges select the support node.
- Support responses are fixed strings. A valid category does not guarantee a correct classification.

## 05 — Agent loop

- `MessagesState` uses a message reducer to accumulate conversation history.
- `*state["messages"]` unpacks that history into the model's input list.
- `bind_tools()` describes tools; `ToolNode` executes requested calls and adds their results.
- `tools_condition` selects tools when requested, otherwise ends the graph.
- Flow: `agent → tools → agent`, repeating until the model answers.
- Stock keys are singular: `laptop`, `phone`. Unknown names return zero.

## 06 — Memory and checkpoints

| Concept | Revision note |
| --- | --- |
| Checkpointer | Saves graph state at execution checkpoints. Pass it to `compile()`. |
| `thread_id` | Identifies a saved conversation. Reuse it to continue; use another for a separate conversation. |
| `InMemorySaver` | Stores checkpoints in the current process; lost when the process exits. |
| `SqliteSaver` | Stores checkpoints in SQLite, allowing reuse across runs with the same database and thread. |
| `get_state(config)` | Returns a snapshot: `values` contains state, `next` lists pending nodes, and `config` identifies the checkpoint. |

Files: `06_inmemorysaver.py` and `06_sqlite.py`.
The SQLite example uses `memory.db` relative to the terminal's working directory. Keep the saver open while using the graph.

## 07 — Human approval

- `interrupt(payload)` pauses execution and surfaces information for a human decision.
- Resume with `Command(resume=decision)` using the same thread and checkpointer.
- The interrupted node restarts when resumed; avoid irreversible work before the interrupt.
- `07_human_approval.py` uses conditional edges to send or cancel.
- `07_human_approval2.py` uses `Command(update=..., goto=...)` to update state and select the next node together.
- These examples only update a status string; they do not actually send a quotation.

## 08 — Parallel execution

- **Fan-out:** start independent branches. **Fan-in:** wait for their results before continuing.
- `08_parallel.py` runs stock, price, and shipping branches; the calculate node waits for all three.
- `08_dynamic_parallel.py` uses `Send("worker", input)` to create one worker task per product at runtime.
- Each worker receives its own input; a reducer combines their result lists.
- Concurrent updates to the same state key generally need a reducer. Do not rely on completion order when combining results.

## 09 — Supervisor and specialist agents

- A supervisor chooses billing, technical, or finish using structured output.
- Specialist agents use their own tools and return an answer to the shared message history.
- Flow: `supervisor → specialist → supervisor`, until the supervisor selects finish.
- `RetryPolicy` retries eligible failed node calls; it does not fix incorrect reasoning.
- `recursion_limit` bounds graph execution steps. Exceeding it raises `GraphRecursionError`.
- Revision check: confirm retry-policy constructor arguments against the installed version. If recursion fails, the final print must not assume `result` was assigned.

## Run and revise

From the project root:

```bash
source .venv/bin/activate
python 06_langgraph/01_basic_graph.py
```

Replace the filename to try another lesson. LLM examples make live Groq requests and may send configured traces; approval examples ask for terminal input. These notes describe the code, not a claim that every example has been tested.
