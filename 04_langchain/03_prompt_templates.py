from dotenv import load_dotenv
from langchain.chat_models import init_chat_model
from langchain_core.prompts import ChatPromptTemplate, MessagesPlaceholder
from langchain.messages import HumanMessage, AIMessage

load_dotenv()

model = init_chat_model(
    model="openai/gpt-oss-20b",
    model_provider="groq",
    temperature=0.1,
)

prompt = ChatPromptTemplate.from_messages([
    ("system", "You are an experienced teacher."),
    MessagesPlaceholder("history"),
    ("human", "{question}")
])

formatted_prompt = prompt.invoke({
    "history": [
        HumanMessage(content="I live in Delhi."),
        AIMessage(content="Got it!")
    ],
    "question": "Where do I live?"
})

# print(formatted_prompt)

response = model.invoke(formatted_prompt)


print(f"Content: {response.content}")
print(f"Input Variables: {prompt.input_variables}")
print(f"Formatted Prompt: {formatted_prompt}")
print(f"Messages: {formatted_prompt.to_messages()}")
print(f"Type: {type(response)}")