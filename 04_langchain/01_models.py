from dotenv import load_dotenv
from langchain.chat_models import init_chat_model

load_dotenv()


# init_chat_model() creates a configured chat model instance using the specified provider
model = init_chat_model(
    model="openai/gpt-oss-20b",
    model_provider="groq",
    temperature=0.1,
)

# invoke() sends the input to the model, waits for the response and returns an AIMessage object
response = model.invoke("Explain AI agents in one sentence.")
print(f"Type: {type(response)}")
print(f"Content: {response.content}")
print(f"Usage Metadata: {response.usage_metadata}")
print(f"Response Metadata: {response.response_metadata}")
print(f"Tool Calls: {response.tool_calls}")