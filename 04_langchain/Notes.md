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
