from langchain_core.output_parsers import StrOutputParser
from langchain_core.runnables import RunnablePassthrough
from rag_setup import (
    ANSWER_PROMPT, create_model, create_embeddings, create_vector_store, format_docs,
)


def main():
    model = create_model()
    store = create_vector_store(create_embeddings())
    retriever = store.as_retriever(search_kwargs={"k": 3})

    # Both branches receive the question: one retrieves context, one passes it on.
    rag_chain = (
        {"context": retriever | format_docs, "question": RunnablePassthrough()}
        | ANSWER_PROMPT
        | model
        | StrOutputParser()
    )
    while True:
        question = input("\nYou: ").strip()
        if question.lower() in {"exit", "quit"}:
            break
        if question:
            print("Assistant:", rag_chain.invoke(question))
            # For incremental output, use rag_chain.stream(question).


if __name__ == "__main__":
    main()
