from groq import Groq
from dotenv import load_dotenv

from schemas import TicketClassification
from prompts import SYSTEM_PROMPT, EXAMPLES
from groq.types import CompletionUsage

load_dotenv()

client = Groq()
MODEL = "openai/gpt-oss-20b"

def classify_ticket(
    ticket: str,
    few_shot: bool = True
) -> tuple[TicketClassification, CompletionUsage | None]:

    messages = [
        {"role": "system", "content": SYSTEM_PROMPT}
    ]

    if few_shot:
        messages.extend(EXAMPLES)

    messages.append({
        "role": "user",
        "content": ticket
    })

    response = client.chat.completions.create(
        model=MODEL,
        messages=messages,
        temperature=0.1,
        response_format={
            "type": "json_schema",
            "json_schema": {
                "name": "ticket_classification",
                "strict": True,
                "schema": TicketClassification.model_json_schema()
            }
        }
    )

    result = TicketClassification.model_validate_json(
        response.choices[0].message.content
    )

    return result, response.usage

if __name__ == "__main__":
    ticket = "I was charged twice for my subscription."

    result, usage = classify_ticket("I was charged twice.")

    print(result.category)
    print(usage.total_tokens)
