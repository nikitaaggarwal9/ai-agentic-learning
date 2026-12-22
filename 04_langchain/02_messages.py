from dotenv import load_dotenv
from langchain.chat_models import init_chat_model
from langchain.messages import SystemMessage, HumanMessage, AIMessage

load_dotenv()

model = init_chat_model(
    model="openai/gpt-oss-20b",
    model_provider="groq",
    temperature=0.1,
)

messages = [
    SystemMessage(content="You are a helpful teacher."),
    HumanMessage(content="My name is Alex."),
    AIMessage(content="Hello Alex!"),
    HumanMessage(content="What is my name?"),
]

response = model.invoke(messages)
print(response.content)
