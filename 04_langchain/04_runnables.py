# Runnable, LCEL, parser, chain vs agent covered.

from dotenv import load_dotenv
from langchain_groq import ChatGroq
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.output_parsers import StrOutputParser


def main():
    load_dotenv()
    model = ChatGroq(model="openai/gpt-oss-20b")
    prompt = ChatPromptTemplate.from_template(
        "Explain {topic} to a {level} learner."
    )
    data = {"topic": "Machine Learning", "level": "beginner"}

    # Runnable: common interface; invoke() performs object-specific work.
    # Without LCEL (uncomment to try):
    # formatted_prompt = prompt.invoke(data)  # ChatPromptValue
    # response = model.invoke(formatted_prompt)  # AIMessage
    # print(response.content)

    # LCEL (LangChain Expression Language): | connects Runnables into a RunnableSequence.
    # Each output becomes the next input. Execution starts on invoke().
    # Without parser (uncomment to try):
    # chain = prompt | model
    # response = chain.invoke(data)
    # print(response.content)

    # StrOutputParser extracts text, not the entire AIMessage.
    # Keep the raw AIMessage if metadata or token usage is needed.
    parser = StrOutputParser()
    chain = prompt | model | parser
    result = chain.invoke(data)
    print(result)  # str; no .content needed

    # Flow: dict -> ChatPromptValue -> AIMessage -> str
    # Chain: developer-defined steps (e.g. ticket classification).
    # Agent: model dynamically selects actions/tools (e.g. trip planning).


if __name__ == "__main__":
    main()
