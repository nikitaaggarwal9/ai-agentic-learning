from pathlib import Path
from graph import build_graph
from langchain.messages import HumanMessage
from langgraph.checkpoint.sqlite import SqliteSaver
from langgraph.types import Command
from langgraph.errors import GraphRecursionError

def run_graph(graph, graph_input, config):

    for update in graph.stream(
        graph_input,
        config=config,
        stream_mode="updates"
    ):
        for node, output in update.items():

            if node != "__interrupt__":
                print(f"[Executed: {node}]")

    return graph.get_state(config)


# Importing this module should not start the interactive chat.
def main():
    with SqliteSaver.from_conn_string(str(Path(__file__).with_name("memory.db"))) as checkpointer:

        graph = build_graph(checkpointer)

        config = {
            "configurable": {
                "thread_id": "customer_001"
            },
            "recursion_limit": 15
        }


        while True:

            query = input("\nYou: ").strip()

            if query.lower() == "exit":
                break

            if not query:
                continue

            try:
                snapshot = run_graph(
                    graph,
                    {"messages": [HumanMessage(content=query)]},
                    config
                )

                while snapshot.interrupts:

                    pending = snapshot.interrupts[0]

                    print("\nHuman approval required:")
                    print(pending.value)

                    choice = input("Approve? (y/n): ").strip().lower()

                    snapshot = run_graph(
                        graph,
                        Command(resume=choice == "y"),
                        config
                    )

                print("Agent:", snapshot.values["messages"][-1].content)

            except GraphRecursionError:
                print("Agent exceeded its execution limit.")

            except Exception as error:
                print(f"Execution failed: {error}")

            # for message in result["messages"]:
            #     message.pretty_print()


if __name__ == "__main__":
    main()
