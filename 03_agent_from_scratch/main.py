from groq import Groq
from dotenv import load_dotenv
from typing import Literal
from pydantic import BaseModel, ConfigDict, ValidationError, Field
import json


class ProductArgs(BaseModel):
    model_config = ConfigDict(extra="forbid")

    product: Literal["laptop", "phone", "tablet"] = Field(
        description="Product name in singular form"
    )

def check_stock(product: str):
    inventory = {
        "laptop": 12,
        "phone": 25,
        "tablet": 8,
    }

    return inventory.get(product.lower(), 0)


def get_price(product: str):
    prices = {
        "laptop": 50000,
        "phone": 25000,
        "tablet": 15000
    }

    return prices.get(product.lower())


available_tools = {
    "check_stock": check_stock,
    "get_price": get_price
}


# tools = [
#     {
#         "type": "function",
#         "function": {
#             "name": "check_stock",
#             "description": "Check available stock for a product",
#             "parameters": {
#                 "type": "object",
#                 "properties": {
#                     "product": {
#                         "type": "string",
#                         "enum": ["laptop", "phone", "tablet"],
#                         "description": "Product name in singular form"
#                     }
#                 },
#                 "required": ["product"],
#             },
#         },
#     }
# ]

# tools.append({
#     "type": "function",
#     "function": {
#         "name": "get_price",
#         "description": "Get the price of a product in INR",
#         "parameters": {
#             "type": "object",
#             "properties": {
#                 "product": {
#                     "type": "string",
#                     "enum": ["laptop", "phone", "tablet"]
#                 }
#             },
#             "required": ["product"]
#         }
#     }
# })



tools = [
    {
        "type": "function",
        "function": {
            "name": "check_stock",
            "description": "Check available stock for a product",
            "parameters": ProductArgs.model_json_schema()
        }
    },
    {
        "type": "function",
        "function": {
            "name": "get_price",
            "description": "Get the price of a product in INR",
            "parameters": ProductArgs.model_json_schema()
        }
    }
]

load_dotenv()
client = Groq()



def execute_tool(tool_call):
    name = tool_call.function.name

    if name not in available_tools:
        return {"error": "Unknown tool"}

    try:
        args = ProductArgs.model_validate_json(
            tool_call.function.arguments
        )

    except ValidationError:
        return {"error": "Invalid tool arguments"}

    try:
        result = available_tools[name](**args.model_dump())

        return {
            "status": "success",
            "result": result
        }

    except Exception:
        return {"error": "Tool execution failed"}




def run_agent(query: str, max_steps: int = 10):
    messages = [
        {
            "role": "system",
            "content": "You are a helpful inventory assistant. "
                       "Use tools to retrieve prices and stock."
        },
        {"role": "user", "content": query}
    ]

    for step in range(max_steps):

        response = client.chat.completions.create(
            model="openai/gpt-oss-20b",
            messages=messages,
            tools=tools,
            tool_choice="auto"
        )

        message = response.choices[0].message

        messages.append(message.model_dump(exclude_none=True))

        if not message.tool_calls:
            return message.content

        # for tool_call in message.tool_calls:
        #     name = tool_call.function.name
        #     arguments = json.loads(tool_call.function.arguments)

        #     result = available_tools[name](**arguments)

        #     print(f"Step {step + 1}: {name} -> {result}")

        #     messages.append({
        #         "role": "tool",
        #         "tool_call_id": tool_call.id,
        #         "content": json.dumps(result)
        #     })

        for tool_call in message.tool_calls:
            result = execute_tool(tool_call)
            print(f"Step {step + 1}: {tool_call.function.name} -> {result}")

            messages.append({
                "role": "tool",
                "tool_call_id": tool_call.id,
                "content": json.dumps(result)
            })

    return "Maximum execution steps reached."



if __name__ == "__main__":
    result = run_agent(
        "Are 5 laptops available? What is their total cost?"
    )

    print(f"Final Answer: {result}")
