# LangChain AI Agent

This project explores how to build an AI agent with LangChain and TypeScript.
The agent can use a multiplication tool and carry context between messages.
The example runs a conversation that uses a previous calculation and then asks
about a mathematical property.

The project brings together these concepts:

- **Memory:** LangGraph's in-memory checkpointer stores conversation state by
  thread ID. Each example run starts a new thread, and its memory is lost when
  the process exits.
- **Tracing:** The DeepEval LangChain callback captures agent execution traces
  during evaluations, including model and tool interactions. The multiplication
  tool also adds operation metadata to the current span when tracing is active.
- **Retrieval-augmented generation (RAG):** Three tools search the same local
  math reference documents before the agent explains a concept.
  `retrieve_math_knowledge` matches predefined keywords without embedding API
  calls; it cannot find paraphrases that lack those keywords.
  `retrieve_math_semantically` uses OpenAI embeddings and LangChain's in-memory
  vector store to rank documents by cosine similarity, including paraphrases.
  Its index is created lazily on the first semantic retrieval,
  reused for the lifetime of the agent, and rebuilt after a restart. Queries
  below the configurable `RETRIEVAL_MIN_SIMILARITY` are excluded; the default
  is an illustrative threshold, not a calibrated relevance guarantee.
  `retrieve_math_from_lancedb` uses the embedded local LanceDB database to
  persist vectors across restarts without Docker. It creates its index on the
  first request and uses cosine similarity with the same threshold.
  References are separate from conversation memory.
- **Evaluations:** DeepEval evaluates independent test cases using task
  completion, step efficiency, and plan adherence metrics. RAG evaluations
  also check the selected document and use contextual precision and faithfulness
  metrics on the actual retrieved context and answer. Plan adherence alone
  does not establish that the agent created a plan.

The execution report displays the thread's accumulated messages, token usage,
and estimated costs. Token prices in `src/config.ts` are placeholders and must
be updated to reflect the model's actual prices. The report does not include
embedding or evaluation-judge costs.

## Project commands

Use Node.js 22 or later. Configure the model and its credentials before running
the agent. The configured model is in `src/config.ts`; environment variables
can be supplied in a local `.env` file. `OPENAI_API_KEY` is required for the
OpenAI embedding model and DeepEval's default judge. Embedding the documents,
embedding each retrieval query, agent calls, and evaluation calls may incur costs.
Embedding model and similarity threshold are configured in `src/config.ts`.
The LanceDB directory is `.lancedb/` by default (also configurable in
`src/config.ts`) and is excluded from Git. A new index is created when the
documents or embedding model name change; older index tables remain on disk.
The database contains document text and vectors, so protect the directory
accordingly. Changing a model's behavior without changing its name requires
manually removing the local index before rebuilding it.
When supplying a custom embeddings implementation to `createMathAgent`, also
provide a LanceDB path and a stable, unique `embeddingModelId` describing its
model and relevant configuration; otherwise the LanceDB tool reports an error.

| Command | Description |
| --- | --- |
| `npm install` | Install project dependencies. |
| `npm run dev` | Run the memory and three retrieval examples from TypeScript. |
| `npm run build` | Compile the application into `dist/`. |
| `npm start` | Run the compiled application; build it first. |
| `npm run check` | Type-check the application without emitting files. |
| `npx tsc -p tsconfig.tests.json` | Type-check the application and tests. |
| `npm test` | Test memory and retrieval, including a temporary LanceDB database, with fake models and no API calls. |
| `npm run test:eval` | Run DeepEval against the real agent, embeddings, and judge; fails when an answer, retrieval, or metric fails. Results can vary between runs. |
