# Progress

- Python basics: covered previously; still learning.
- Groq API: first example ran successfully. Understanding is in progress.
- Ticket sorter: built a schema, labelled dataset, prompts, Groq classifier, and evaluation script. See [project notes](ticket_sorter/README.md).
- Verified: an earlier version classified one ticket with Groq. The current zero-shot and few-shot evaluation has not yet been verified in this session.
- Next: run the evaluation, inspect mistakes, and compare prompt versions.
- Agent from scratch: requested a Groq tool call for inventory; tool execution and calculations are next.
- LangChain: added models, messages, prompt templates with history, runnable chains, and structured output. Fixed missing imports; latest lessons await live verification.
- Milestone [05 — AI Customer Support Desk](05_ai_customer_support_desk/README.md): built tools, customer ownership checks, an agent with guardrails and refund approval, evaluation, and tracing. Direct assertions pass; live approval and guardrail coverage remain to do.
- Milestone [06 — LangGraph](06_langgraph/Notes.md): created a basic graph to learn state, nodes, edges, compilation, and invocation.
- LangGraph: added a state reducer example comparing score replacement with accumulating logs.
- LangGraph: added conditional edges to route queries between billing and technical support.
- LangGraph: added structured LLM classification with billing, technical, and general routing.
- LangGraph: added an agent loop with MessagesState, ToolNode, and conditional tool routing.
- Milestone [07 — Support Agent](07_support_agent/README.md): implemented model/tool loop, SQLite history, approval interrupts, and seven local tests. Mock order persistence and authentication remain outside scope.
- Milestone [08 — RAG](08_rag/Notes.md): explored document loading, character/token/semantic splitting, embeddings, FAISS, and Chroma. Added basic RAG, advanced retrieval, Ragas evaluation, and agentic routing/grading with bounded retries. Shared setup, paths, and import guards reviewed; live evaluation remains unverified.
- RAG: added and ran character-based text splitting; the sample produces three chunks.
- Milestone [09 — Knowledge Assistant](09_knowledge_assistant/README.md): added four source documents, ingestion, hybrid/reranked retrieval, cited answers, graph verification, and SQLite chat memory. README records run instructions and known retry/index limitations; evaluation and tests remain placeholders.
