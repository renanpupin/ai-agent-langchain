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

## Chat interface

The assistant-ui chat replaces fixed prompts with interactive conversations.
Its local Fastify API accepts both text and structured LangChain text blocks.

![Math Agent chat showing explanations of multiplication and the distributive property](docs/images/math-agent-chat.png)

Start the local API and UI in separate terminals:

```bash
npm run ui:api
npm run ui:dev
```

Open `http://127.0.0.1:5173`. The server retains each conversation in memory;
**New conversation** starts a separate thread. Conversations are lost when the
API restarts or the page is reloaded. Responses are returned after the agent
finishes; streaming and tool-call visualization are not enabled. The API and
development UI bind to localhost and are intended for local use only, not as
an authenticated production deployment. API keys stay on the server.

### Tool activity and guardrails

The API terminal prints JSON events for each chat or approval execution, grouped
by a fresh `executionId`. `tool.requested` means the model proposed a call;
`tool.started` and `tool.completed` show actual execution. A
`tool.validation_rejected` event means a proposed `multiply` call failed its
schema validation before execution. `tool.failed` reports other tool errors,
and `run.limit_reached` reports model or tool-call limits. A `run.finished`
event includes the outcome and the number of proposed calls. Approval resumes
have their own execution ID and record the review decision; they do not replay
previous proposals.

To check the multiplication guardrail, run the API in a terminal and ask the
chat to multiply `1000000001` by `2`. If the model proposes the tool call with
that operand, look for `tool.validation_rejected` for `multiply`. If no tool
call is proposed, the model may answer directly and the tool's guardrail was
not exercised; the numerical answer alone does not demonstrate enforcement.
Events are shown in the **API terminal**, not in the chat interface, and arrive
as execution progresses. They omit prompts, responses, tool arguments, tool
outputs, session IDs, and error details. Other existing error logs and tracing
systems may still include sensitive information; protect their output separately.

## Project commands

Use Node.js 22.12 or later. Configure the model and its credentials before running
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
| `npm run ui:api` | Start the local chat API on port 3001. |
| `npm run ui:dev` | Start the chat UI on port 5173; requires the API. |
| `npm run ui:build` | Build the chat UI into `ui/dist/`. |
| `npm run ui:preview` | Preview the built UI on port 4173; requires the API. |
| `npm run ui:check` | Type-check the chat UI. |
| `npm run build` | Compile the application into `dist/`. |
| `npm start` | Run the compiled application; build it first. |
| `npm run check` | Type-check the application without emitting files. |
| `npx tsc -p tsconfig.tests.json` | Type-check the application and tests. |
| `npm test` | Test memory, retrieval, and the local chat API with fake models and no API calls. |
| `npm run test:eval` | Run DeepEval against the real agent, embeddings, and judge; fails when an answer, retrieval, or metric fails. Results can vary between runs. |
