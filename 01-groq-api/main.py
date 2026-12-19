from groq import Groq
from dotenv import load_dotenv

load_dotenv()

client = Groq()

# response = client.chat.completions.create(
#     model="openai/gpt-oss-20b",
#     messages=[
#         {
#             "role": "user",
#             "content": "srk"
#         }
#     ]
# )

def ask_llm(prompt: str) -> str:
    response = client.chat.completions.create(
        model="openai/gpt-oss-20b",
        messages=[
        {
            "role": "user",
            "content": prompt
        }
        ],
        temperature=0.8,
        top_p=1,
        max_completion_tokens=500
    )

    return response.choices[0].message.content or ""


print("answer starts here-------------")
# print(ask_llm("What is LangChain?"))
print(ask_llm("Suggest 3 names for an AI SaaS."))

# print(response.choices[0].message.content)
# print(response.model_dump_json(indent=2))
