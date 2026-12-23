# LangChain notes

## Chat models

- `init_chat_model()` configures a chat model with a provider, model name, and settings. It does not send a request.
- `invoke()` sends an input, waits for the response, and returns an `AIMessage`.
- In `01_models.py`, `load_dotenv()` loads the Groq API key; `model_provider="groq"` selects the integration.

### AIMessage fields

| Field | Contains |
| --- | --- |
| `content` | Generated response content |
| `usage_metadata` | Token usage, when available |
| `response_metadata` | Provider-specific response information |
| `tool_calls` | Tool calls requested by the model, if any |

For example, `response.content` reads the answer from the message object. The current lesson prints these fields so we can inspect them.

### Ways to call a model

| Method | Purpose |
| --- | --- |
| `invoke()` | Send one input and wait for the response |
| `ainvoke()` | Send one input asynchronously |
| `batch()` | Process multiple inputs |
| `stream()` | Receive output incrementally |

## Messages

- `SystemMessage` gives the model instructions for how to behave.
- `HumanMessage` represents a user's message.
- `AIMessage` represents an assistant's message.
- A list of messages provides conversation context in order. In `02_messages.py`, the name is available because we send the earlier message again; the model does not remember it automatically between separate calls.

## Prompt templates

- `ChatPromptTemplate.from_messages()` creates a reusable template containing messages and placeholders such as `{topic}`.
- `prompt.invoke()` fills those placeholders using a dictionary; it does not call the model.
- `model.invoke()` sends the formatted messages to the model.


## Conversation placeholders

- `MessagesPlaceholder("history")` inserts a list of earlier messages into a prompt.
- Pass `history` and the new `question` to `prompt.invoke()` to build the conversation.

## Runnables and chains

- A Runnable has methods such as `invoke()`; the work depends on the object.
- LCEL uses `|` to connect steps: `prompt | model | parser`. Each output becomes the next input.
- `StrOutputParser()` extracts text from the model response. The result is a string, so no `.content` is needed.
- A chain follows steps defined by the developer; an agent lets the model choose tools or actions.

## Structured output

- Pydantic defines the allowed fields and values.
- `model.with_structured_output(TicketClassification, method="json_schema", strict=True)` prepares schema-based output; `invoke()` sends the request.
- A successful call returns a validated Pydantic object. Access fields directly or use `model_dump()` to get a dictionary.
- Valid structure does not guarantee a correct classification.

## Tools and agents — parts 6–7

- `@tool` turns a Python function into a LangChain tool; its docstring describes its purpose.
- `bind_tools(TOOLS)` lets the model request tools. In part 6, Python reads `tool_calls`, selects a tool from the registry, and invokes it. This example prints the result without sending it back for a final answer.
- `create_agent(model, tools=TOOLS)` manages the model/tool loop. Its result contains conversation messages; `result["messages"][-1].content` reads the last message.
- The current stock and price tools use fixed dictionaries. Product names must match the singular keys, such as `laptop`; unknown names return zero.

## Conversation memory — part 8

- A checkpointer saves conversation state between agent calls.
- Calls using the same `thread_id` share that conversation. Use a different ID for a separate conversation.
- `InMemorySaver()` stores state only in the current process; it is lost when the program exits.

## Async, streaming and batch — part 9

- `ainvoke()` waits asynchronously for a complete response. `await` lets other async tasks progress while waiting.
- `asyncio.gather()` runs independent calls concurrently and returns results in input order.
- `stream()` and `astream()` deliver output in chunks; streaming does not necessarily reduce total response time.
- `batch()` and `abatch()` process multiple inputs. `max_concurrency` limits simultaneous calls, not the total number of requests.
- Agent streaming with `stream_mode="updates"` reports workflow updates. This example is currently commented out, as are synchronous streaming and batch.

## Middleware — part 10

- Middleware adds behavior around agent execution.
- `ModelCallLimitMiddleware(run_limit=5)` limits model calls per run; `ToolCallLimitMiddleware(run_limit=4)` limits tool calls.
- `PIIMiddleware("email", strategy="redact", apply_to_input=True)` redacts detected emails in input before model processing. It is not a guarantee that all sensitive data is removed.
- Tracing records execution; evaluation measures quality. Both are mentioned in comments but are not implemented in this lesson.