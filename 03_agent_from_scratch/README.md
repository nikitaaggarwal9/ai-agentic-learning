# Inventory agent from scratch

We built a Python assistant that uses Groq to answer questions about stock and prices. The values come from two Python dictionaries in `main.py`.

**Revision shortcut** — The model requests a tool. Python runs it and adds the result to the conversation. The model can then request another tool or answer the user.

## 1. Describe a tool to the model

We started with `check_stock(product)`. Calling `check_stock("laptop")` returns `12`.

A **tool schema** tells the model the function’s name, what it does and which arguments it accepts. We passed these descriptions in `tools`. With `tool_choice="auto"`, the model can request a tool or answer directly.

When the model requests `check_stock`, it still doesn’t know the stock count.

## 2. Execute the requested function

A **tool registry** maps names to Python functions. Selecting a function by name at runtime is called **dynamic dispatch**.

```python
available_tools = {"check_stock": check_stock}
name = tool_call.function.name
arguments = json.loads(tool_call.function.arguments)
result = available_tools[name](**arguments)
```

- `check_stock` without parentheses stores the function for later.
- `json.loads()` converts the JSON string into a Python dictionary.
- If `arguments` is `{"product": "laptop"}`, then `**arguments` passes `product="laptop"`.

**Why we got 0 instead of 12** — The model supplied `"laptops"`. Our dictionary contained `"laptop"`, so `.get(..., 0)` returned its fallback value. We added an `enum` listing the accepted product names.

## 3. Send the result back to the model

Printing `12` only shows it in the terminal. We added the assistant’s request and the tool’s result to `messages` before calling Groq again.

| Role | What it contributes |
|---|---|
| `system` | Instructions for the inventory assistant |
| `user` | “Are laptops in stock?” |
| `assistant` | Request to call `check_stock` |
| `tool` | Stock count returned by Python |
| `assistant` | Answer based on that count |

`tool_call_id` matches the result to the request. `json.dumps(result)` converts the Python result into a JSON string for the tool message.

## 4. Let the model choose between tools

We added `get_price` in two places.

| Variable | Purpose |
|---|---|
| `tools` | Describes both functions to the model |
| `available_tools` | Gives Python the actual functions to execute |

A stock question calls for `check_stock`. A price question calls for `get_price`. The same dispatch code works for both.

## 5. Repeat until the model answers

We replaced the fixed sequence of two API calls with a loop inside `run_agent()`. The **state** is the growing `messages` list. Each new call to `run_agent()` starts with a fresh list.

**Example question** — “Are 5 laptops available? What is their total cost?”

| Possible step | Result |
|---|---|
| 1. Check stock | 12 laptops available |
| 2. Get unit price | ₹50,000 per laptop |
| 3. Answer | Yes. Five laptops cost ₹2,50,000. |

This is an illustrative sequence. The model can choose a different order.

## 6. Validate requests and limit execution

We moved validation and execution into `execute_tool()`. Both tools accept the same argument, so they share one Pydantic model.

```python
from typing import Literal
from pydantic import BaseModel, ConfigDict, Field

class ProductArgs(BaseModel):
    model_config = ConfigDict(extra="forbid")
    product: Literal["laptop", "phone", "tablet"] = Field(
        description="Product name in singular form"
    )
```

| Code | What it does |
|---|---|
| `Literal[...]` | Allows only the three listed product names |
| `extra="forbid"` | Rejects unexpected fields |
| `Field(description=...)` | Explains the argument to the model |
| `ProductArgs.model_json_schema()` | Generates the parameters section we previously wrote by hand |
| `ProductArgs.model_validate_json(...)` | Parses and validates the model’s arguments before execution |
| `args.model_dump()` | Produces a dictionary for `**` unpacking |

The executor checks the tool name first. Invalid arguments raise `ValidationError`. We handle that separately from errors raised while running the function. The loop sends the result or error back to the model.

**When does the loop stop?** If the model requests no tools, we return its answer. If the loop uses all `max_steps` iterations, we return a limit message. With `max_steps=10`, the loop can call the model up to ten times.

## Quick self-check

1. Why did the original lookup return 0 for `"laptops"`? What happens now if that same argument reaches `execute_tool()`?
2. Why do we need both `tools` and `available_tools`?
3. Why does the model need another API call after Python retrieves the price?

<details>
<summary>Check your answers</summary>

1. The plural key was missing, so the lookup used its fallback. Pydantic now rejects the plural before the lookup runs.
2. The model reads the descriptions. Python uses the registry to find and run the selected function.
3. The price exists locally until we include the tool result in the messages sent to the model.

</details>
