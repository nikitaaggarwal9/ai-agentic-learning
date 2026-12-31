from ragas import EvaluationDataset, evaluate
from ragas.llms import LangchainLLMWrapper
from ragas.embeddings import LangchainEmbeddingsWrapper
from ragas.metrics import (
    Faithfulness, ResponseRelevancy, LLMContextPrecisionWithReference, LLMContextRecall,
)
from ragas.run_config import RunConfig
from rag_setup import (
    BASE_DIR, ANSWER_PROMPT, create_model, create_embeddings,
    create_vector_store, format_docs,
)

test_cases = [
    {
        "question": "What is the refund period?",
        "reference": "Refund requests must be submitted within 7 days of delivery."
    },
    {
        "question": "Do refunds require approval?",
        "reference": "All refunds require human approval."
    },
    {
        "question": "How long does standard delivery take?",
        "reference": "Standard delivery takes 3 to 5 business days."
    },
    {
        "question": "Is accidental damage covered?",
        "reference": "Accidental damage is not covered."
    }
]


def main():
    model = create_model()
    embeddings = create_embeddings()
    retriever = create_vector_store(embeddings).as_retriever(search_kwargs={"k": 3})
    evaluation_data = []
    for test in test_cases:
        docs = retriever.invoke(test["question"])
        # Evaluate the exact context used to generate this answer, not a second retrieval.
        response = model.invoke(ANSWER_PROMPT.invoke({
            "context": format_docs(docs), "question": test["question"]
        }))
        evaluation_data.append({
            "user_input": test["question"],
            "retrieved_contexts": [doc.page_content for doc in docs],
            "response": response.content,
            "reference": test["reference"],
        })

    # Explicit wrappers avoid silently falling back to a different provider.
    result = evaluate(
        dataset=EvaluationDataset.from_list(evaluation_data),
        metrics=[Faithfulness(), ResponseRelevancy(),
                 LLMContextPrecisionWithReference(), LLMContextRecall()],
        llm=LangchainLLMWrapper(model),
        embeddings=LangchainEmbeddingsWrapper(embeddings),
        run_config=RunConfig(max_workers=1),
        raise_exceptions=True,
    )
    print(result)
    result.to_pandas().to_csv(BASE_DIR / "rag_evaluation_results.csv", index=False)


if __name__ == "__main__":
    main()
