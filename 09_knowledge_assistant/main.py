from langgraph.checkpoint.sqlite import SqliteSaver
from langgraph.errors import GraphRecursionError
from langchain_core.messages import HumanMessage

from config import MEMORY_DB
from graph import build_graph, build_source_map


def print_sources(state):

    if not state["citations"]:
        return

    source_map = build_source_map(
        state["documents"]
    )

    print("\nSources:")

    for source_id in dict.fromkeys(state["citations"]):

        doc = source_map[source_id]

        source = doc.metadata["source"]
        page = doc.metadata.get("page_number")

        location = (
            f", Page {page}" if page else ""
        )

        print(f"[{source_id}] {source}{location}")


def run_graph(graph, question, config):

    for update in graph.stream(
        {
            "messages": [
                HumanMessage(content=question)
            ]
        },
        config=config,
        stream_mode="updates"
    ):

        for node in update:
            print(f"[Executed: {node}]")

            # if node == "verify":
            #     print("\n--- Verification Debug ---")
            #     print("Citations valid:", state["citations_valid"])
            #     print("Grounded:", state["grounded"])
            #     print("Answer relevant:", state["answer_relevant"])
            #     print("Attempts:", state["attempts"])

    return graph.get_state(config).values



def main():

    thread_id = input(
        "Conversation ID: "
    ).strip() or "user_001"

    config = {
        "configurable": {
            "thread_id": thread_id
        },
        "recursion_limit": 40
    }

    with SqliteSaver.from_conn_string(
        str(MEMORY_DB)
    ) as checkpointer:

        graph = build_graph(checkpointer)

        print("\nKnowledge Assistant")
        print("Type exit to quit.")

        while True:

            question = input("\nYou: ").strip()

            if question.lower() in ("exit", "quit"):
                break

            if not question:
                continue

            try:

                state = run_graph(
                    graph, question, config
                )

                print("\nAssistant:", state["answer"])

                print_sources(state)

                print(
                    "\nRetrieval attempts:",
                    state["attempts"]
                )

            except GraphRecursionError:

                print("Execution limit reached.")

            except Exception as error:

                print("Request failed:", error)


if __name__ == "__main__":
    main()