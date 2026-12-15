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
- **Retrieval-augmented generation (RAG):** Several tools search local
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
  `retrieve_math_agentically` evaluates keyword-search coverage and optionally
  reformulates once; see [Agentic RAG](docs/agentic-rag.md) for limitations.
  `retrieve_math_with_review` uses a LangGraph workflow and a model to assess
  document relevance, then optionally reformulates and searches again.
  `retrieve_documents` searches explicitly ingested `.txt` and `.md` files.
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

For an explanation of the architecture, concepts, workflow, and design
principles, see [Architecture, concepts, and principles](docs/architecture-and-concepts.md).

### Concepts at a glance

| Concept | Why it is used |
|---|---|
| **LangChain agent** | Combines a language model, instructions, and tools to decide how to handle a request. |
| **Tool calling** | Lets the model propose specific operations that application code validates and executes. |
| **Zod schemas** | Validate tool arguments and structured outputs before the application accepts them. |
| **LangGraph** | Orchestrates explicit workflow steps, decisions, resumptions, and interruptions. |
| **Conversation memory (`MemorySaver`)** | Keeps state per conversation while the process runs; it is currently lost when the API restarts. |
| **Context window** | Limits how much recent conversation is sent to the model on each turn. |
| **Keyword RAG** | Retrieves local references without making embedding calls. |
| **Semantic RAG and embeddings** | Finds related passages even when a query uses different wording. |
| **Ingestion and chunking** | Prepares `.txt` and `.md` files as searchable passages while retaining source and chunk information. |
| **LanceDB** | Stores vectors locally and supports semantic search across restarts. |
| **Agentic RAG** | Assesses retrieval coverage and can reformulate a query to search again. |
| **Model-based relevance assessment** | Judges whether retrieved documents appear relevant and sufficient, without proving factual correctness. |
| **Visible sources** | Shows which documents were retrieved so readers can inspect the evidence. |
| **Human-in-the-loop (HITL)** | Pauses annotation writes or incomplete-evidence flows for an explicit human decision. |
| **Input and output guardrails** | Block or redact certain sensitive data and help constrain invalid arguments and excessive calls. |
| **Structured output** | Produces a validated, predictable response shape for downstream use. |
| **Callbacks and events** | Expose workflow steps and tool outcomes instead of inferring execution only from the final answer. |
| **Execution metrics** | Track latency, token usage, and estimated cost when provider data is available. |
| **Offline regression evaluations** | Repeatedly test retrieval and integration behavior with scripted cases and no live model calls. |
| **DeepEval with live models** | Evaluates semantic quality using real model calls, which can vary and incur costs. |
| **Fastify API and assistant-ui** | Separate the chat interface from agent execution and keep provider credentials on the server. |
| **Provenance and uncertainty** | Avoid treating retrieved documents or a `sufficient` judgment as proof that an answer is correct. |

## Chat interface

The assistant-ui chat replaces fixed prompts with interactive conversations.
Its local Fastify API accepts both text and structured LangChain text blocks.

![Math Agent chat showing explanations of multiplication and the distributive property](docs/images/math-agent-chat.png)

### Technical architecture

The screenshot above shows the user experience; this component view shows
where each responsibility lives. The browser talks to the local API, while
model and embedding providers are called from the server. Solid arrows show
runtime calls or data flow; dashed arrows show telemetry.

<!-- Keep this component diagram and the workflow below aligned with the implementation. -->
```mermaid
flowchart TB
    User([User])

    subgraph Client["Client"]
        UI["assistant-ui chat"]
    end

    subgraph Server["API boundary - Fastify on localhost"]
        API["Chat API"]
        InputGuard["Input guardrail"]
        OutputGuard["Output guardrail"]
        API --> InputGuard
        OutputGuard --> API
    end

    subgraph AgentLayer["Agent orchestration - LangChain and LangGraph"]
        Agent["Math agent"]
        Middleware["Middleware - validation, limits, context window"]
        Checkpointer[("MemorySaver - in-memory thread state")]
        Agent --- Middleware
        Agent <--> Checkpointer
    end

    subgraph ToolLayer["Tools"]
        MathTool["multiply - deterministic calculation"]
        AnnotationTool["save_annotation - requires approval"]
        KeywordTool["Keyword retrieval"]
        SemanticTool["Semantic retrieval"]
        ReviewedTool["retrieve_math_with_review"]
        FilesTool["retrieve_documents"]
    end

    subgraph Retrieval["Reviewed RAG workflow"]
        Search["Search"]
        Assess["Model assesses relevance and sufficiency"]
        Rewrite["Reformulate query"]
        Status{"Status"}
        Search --> Assess
        Assess -->|insufficient and retry available| Rewrite
        Rewrite --> Search
        Assess --> Status
        Status -->|sufficient| Accepted["Relevant evidence"]
        Status -->|partial or not_found| Review["Human review interrupt"]
        Review -->|approve, status unchanged| Accepted
        Review -->|reject, remove evidence| Rejected["Rejected evidence"]
    end

    subgraph DataLayer["Local data"]
        MathDocs[("Math reference corpus")]
        SourceFiles["UTF-8 .txt and .md files"]
        Ingestion["Explicit ingestion - chunking and embeddings"]
        VectorDB[("LanceDB - local vector index")]
        AnnotationStore[("AnnotationStore - in-memory")]
        SourceFiles --> Ingestion --> VectorDB
    end

    subgraph Providers["Configured providers"]
        ChatModel["Chat model - agent and RAG evaluator"]
        EmbedModel["Embedding model"]
    end

    subgraph Telemetry["Observability and evaluation"]
        Metrics["Run metrics - latency, tokens, estimated cost"]
        Events["Structured agent, tool, and RAG events"]
        Eval["Offline regression tests"]
    end

    User --> UI
    UI -->|chat or review request| API
    InputGuard --> Agent
    Agent <--> ChatModel
    Agent --> MathTool
    Agent --> AnnotationTool
    Agent --> KeywordTool
    Agent --> SemanticTool
    Agent --> ReviewedTool
    Agent --> FilesTool

    MathTool --> Agent
    AnnotationTool --> AnnotationStore
    AnnotationStore --> AnnotationTool
    KeywordTool --> MathDocs
    SemanticTool --> MathDocs
    SemanticTool --> EmbedModel
    ReviewedTool --> Search
    FilesTool --> VectorDB
    Ingestion --> EmbedModel
    Search --> MathDocs
    Search --> VectorDB
    VectorDB --> EmbedModel
    Assess --> ChatModel
    Rewrite --> ChatModel
    Accepted --> ReviewedTool
    Rejected --> ReviewedTool
    Agent --> OutputGuard
    API -->|answer, sources, metrics| UI
    Review -. pending decision .-> API
    API -. approval or rejection .-> Review
    Agent -. callbacks .-> Metrics
    Agent -. callbacks .-> Events
    Eval -. verifies deterministic wiring .-> Agent

    classDef boundary fill:#e8f1ff,stroke:#2563eb,color:#172554;
    classDef orchestration fill:#f3e8ff,stroke:#9333ea,color:#3b0764;
    classDef tool fill:#ecfdf5,stroke:#059669,color:#064e3b;
    classDef data fill:#fff7ed,stroke:#ea580c,color:#7c2d12;
    classDef provider fill:#fef2f2,stroke:#dc2626,color:#7f1d1d;
    classDef observability fill:#f1f5f9,stroke:#475569,color:#0f172a;

    class UI,API,InputGuard,OutputGuard boundary
    class Agent,Middleware,Checkpointer orchestration
    class MathTool,AnnotationTool,KeywordTool,SemanticTool,ReviewedTool,FilesTool tool
    class MathDocs,SourceFiles,Ingestion,VectorDB,AnnotationStore data
    class ChatModel,EmbedModel provider
    class Metrics,Events,Eval observability
```

**Reading the diagram:** group boxes are application layers, not deployment
containers. `MemorySaver` and `AnnotationStore` are in-memory; LanceDB is local
disk storage. Only the reviewed workflow includes model-based relevance and
human review for incomplete evidence. Offline evaluations use scripted cases
and do not establish live model quality.

### Agent and reviewed retrieval flow

```mermaid
flowchart TD
    Input[User message] --> Guard[Input guardrail]
    Guard --> Agent[Agent selects an action]
    Search["Search ingested files, then math references"]
    Evaluate[Evaluate relevance and sufficiency]
    Reformulate[Reformulate query]
    EvidenceReview["Human reviews incomplete evidence"]
    Result[Return sufficient evidence and sources]
    Approved["Continue with partial status"]
    Rejected["Continue without rejected evidence"]

    Agent -->|math or other tool| Tool[Run tool]
    Tool --> Agent
    Agent -->|reviewed retrieval| Search
    Search --> Evaluate
    Evaluate -->|sufficient| Result
    Evaluate -->|retry available| Reformulate
    Reformulate -->|new query| Search
    Reformulate -->|same query| EvidenceReview
    Evaluate -->|partial or not_found| EvidenceReview
    EvidenceReview -->|approve, status unchanged| Approved
    EvidenceReview -->|reject, remove evidence| Rejected
    Result --> Agent
    Approved --> Agent
    Rejected --> Agent
    Agent -->|annotation| AnnotationReview[Human approves or rejects annotation]
    AnnotationReview --> Agent
    Agent --> Output[Output guardrail]
    Output --> Chat[Chat answer, sources and activity]
```

Start the local API and UI in separate terminals:

```bash
npm run ui:api
npm run ui:dev
```

Open `http://127.0.0.1:5173`. The server retains each conversation in memory;
**New conversation** starts a separate thread. Conversations are lost when the
API restarts or the page is reloaded. Responses are returned after the agent
finishes; streaming is not enabled. Reviewed RAG workflow steps are displayed
with the response. The API and development UI bind to localhost and are
intended for local use only, not as an authenticated production deployment.
API keys stay on the server.

### Retrieved sources

When a retrieval tool actually returns documents, the chat
shows their titles and IDs under the corresponding response or approval. A
review continuation shows only documents retrieved during that review; sources
retrieved before approval remain with the earlier message. Multiple results
with the same document ID are listed once per execution. No source list is
shown when retrieval returns nothing or no retrieval tool is run. Sources
come from successful tool results, not from claims in the model's answer or
the accumulated checkpoint, and retrieval queries and document contents are
not included in the source list. This list indicates what was retrieved, not
that the answer is faithful to those documents. Source labels also pass the
chat output guardrail.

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
These tool events are shown in the **API terminal** as execution progresses.
Reviewed RAG steps are also displayed in the chat after execution, with
per-step latency and estimated model cost when available. They omit queries
and document content. The terminal events omit prompts, responses, tool
arguments, tool outputs, session IDs, and error details. Other existing error
logs and tracing systems may still include sensitive information; protect
their output separately.

### Chat input and output guardrails

The local chat API checks text for email addresses and payment card numbers
using LangChain's built-in detectors. Input containing a detected value is
rejected with HTTP 422 before invoking the agent; remove it and retry. The
detected values are not included in the error or guardrail events. Final chat
and review text is returned with detected values replaced by
`[REDACTED_EMAIL]` or `[REDACTED_CREDIT_CARD]` and a visible notice. Normal
math messages and answers are not modified.

If a generated approval request contains detected values, the preview is
redacted and approval is disabled on both the UI and API. Reject it to resume
the conversation without performing the action. Other approval requests keep
their normal approve/reject behavior.

Try sending `Contact me at test@example.com`: the chat shows a guardrail error
and the API terminal logs `guardrail.input_blocked`. To exercise output
redaction, ask the agent to repeat that address without including it literally
in the input; model responses can vary. The terminal logs
`guardrail.output_redacted` when an answer is changed.

These are illustrative **API boundary** checks, not comprehensive PII
protection: the built-in email and card detectors can miss formats or flag
non-sensitive text. The card detector checks a limited number format and Luhn
checksum. The browser has already received the input, and model-generated
content may already have reached the provider, checkpoints, callbacks, or
other logs before the output check. Tool arguments and tool results are not
generally inspected; only displayed approval previews are guarded as described
above. The CLI and direct agent invocations bypass these API checks.

### Conversation context window

The agent sends the six most recent user turns to the model, including each
turn's tool calls and results. The system prompt is preserved. Earlier turns
remain in the in-memory checkpoint but are not sent to the model, so the model
may forget details from them. This is a turn-count limit, not a token budget:
one large turn can still exceed the model's context limit. It does not summarize
or persist history; restart still clears memory.

To try it, introduce a distinctive fact, then send at least six more messages
and ask the model to recall that fact. Responses vary; for a deterministic check
run `node --import tsx --test tests/context-window.test.ts`.

### Agentic retrieval

Ask the chat to use **agentic RAG** to explain how to expand brackets. The
`retrieve_math_agentically` tool searches the keyword index, checks a
deterministic coverage heuristic and can reformulate once. Its sources appear
under the response. The model may choose a different tool; inspect the terminal
events to confirm which tool ran. This is not a model-based relevance judge;
see [Agentic RAG](docs/agentic-rag.md) for the behavior and limitations.

### LangGraph workflow with model evaluation

Ask the chat: **“Use the model-reviewed LangGraph RAG workflow to explain how
multiplication expands brackets.”** The agent can choose
`retrieve_math_with_review`, which runs `search → evaluate → reformulate →
search → evaluate → finish` as needed, with at most two searches. The model
assesses relevance and sufficiency using a validated structured response; it
can also propose a new query. The terminal prints `rag.workflow_finished`
with the visited steps, stop reason and status without logging the question.
The source list contains only returned documents judged relevant. `partial`
and `not_found` trigger a human review in the chat and must not be treated as
sufficient evidence. Approval retains the incomplete evidence but does not
make it sufficient; rejection removes it. After either decision the API returns
a conservative notice rather than a substantive answer. See
[human review](docs/human-in-the-loop.md#reviewing-incomplete-agentic-rag-evidence).

When an ingested document index is available, the workflow first searches it
semantically on each attempt. If there are no matching chunks or no populated
index, it searches the math references by keyword instead. Index and embedding
errors are surfaced; they do not trigger a silent fallback. The existing
deterministic agentic tool, semantic search and LanceDB remain separate for
comparison. Model
judgments can be wrong, and the graph cannot guarantee factual correctness or
faithfulness. It makes up to two evaluation calls and one reformulation call
per tool invocation, in addition to the agent's own model calls. These calls
can incur costs and appear in execution metrics, but are **not** counted by the
agent's model-call middleware limit. The tool-call limit still applies. The
model and query are sent to the configured provider, and tracing providers
may capture their contents. See [Agentic RAG](docs/agentic-rag.md) for details.

### Ingesting local documents

Put UTF-8 `.txt` or `.md` files in a directory and run
`npm run rag:ingest -- ./my-documents`. The command chunks and indexes them in
local LanceDB; ask the agent to search the ingested documents afterward.
For a ready-to-use sample corpus and suggested questions, see
[`examples/rag-documents/`](examples/rag-documents/) and
[the walkthrough](docs/rag-documents.md).
Indexing sends text to the configured embedding provider, and searches send
queries to that provider; these calls can incur costs. Re-run ingestion after
changing files. See [RAG with local files](docs/rag-documents.md) for
supported formats, privacy, fallback behavior and index management.

### Regression evaluations

`npm run test:regression` runs a deterministic offline suite and prints results
by category. It covers tool wiring, validation, keyword and semantic retrieval,
API guardrails, and HITL approval and rejection using a scripted model and fake
embeddings. Reviewed RAG cases also report retrieval precision and recall and
literal support for scripted answer claims. They do **not** evaluate real-model
tool selection, relevance judgments or answer quality; see
[Agentic RAG](docs/agentic-rag.md#offline-regression-evaluation) for details.
`npm run test:eval` runs the separate DeepEval evaluations against real models;
it requires credentials and may incur costs.

### Structured output

Run the opt-in CLI example:

```bash
npm run structured -- "What is 8 multiplied by 6?"
```

The regular agent runs first; a second model call converts its answer into a
Zod-validated object with `result` (string or null), `explanation`, and
`sourceIds`. IDs are checked against sources actually retrieved during that
execution; invented IDs cause an error. The command prints those sources
separately. Validation ensures the shape and source membership, not arithmetic
correctness or faithfulness. Malformed results fail explicitly; there is no
silent fallback. An approval interrupt is not resumed by this command: use
the web chat for actions requiring human review.

This example uses the configured model and makes an additional model call,
which can incur costs. It uses a fresh in-memory thread and does not change the
normal chat response format. As with other CLI examples, the chat API's
input/output PII guardrails do not apply.

### Execution metrics

Each chat or approval response shows execution duration, observed model calls,
input/output tokens and an estimated model cost. Approval and resume are
measured separately; human waiting time is excluded. Usage is summed only for
calls in that execution, not previous checkpoint messages. If a provider omits
usage, token totals are marked partial or unavailable. Cost is unavailable
unless all calls report usage and both USD-per-million token prices in
`src/config.ts` are positive; the default prices are placeholders. Estimates
exclude embeddings, evaluation judges, provider-specific discounts and other
charges. Failed model calls count toward the total but have unknown usage.
Use the provider's billing for actual costs. Runs that fail without an answer
still report duration through the terminal events, not in the chat.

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
| `npm run structured -- "question"` | Run an agent question and print a validated structured answer. |
| `npm run rag:ingest -- <directory>` | Index local UTF-8 text and Markdown files for retrieval. |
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
| `npm run test:regression` | Run the offline regression scorecard with scripted models. |
| `npm run test:eval` | Run DeepEval against the real agent, embeddings, and judge; fails when an answer, retrieval, or metric fails. Results can vary between runs. |
