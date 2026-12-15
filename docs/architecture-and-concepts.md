# Architecture, concepts, and principles

This guide explains how agents, memory, tools, RAG, guardrails, human review,
evaluation, and observability fit together in this application. It describes
the implemented behavior, not a production architecture or guarantees that a
language model cannot provide.

For operational instructions, also see:

- [Agentic RAG and evaluations](agentic-rag.md)
- [Document ingestion](rag-documents.md)
- [Human-in-the-loop review](human-in-the-loop.md)

## Overview

```mermaid
flowchart LR
    User[User] --> UI[assistant-ui]
    UI -->|message or decision| API[Local Fastify API]
    API --> InputGuard[Input guardrail]
    InputGuard --> Agent[LangChain agent]
    Agent <--> Checkpoint[In-memory LangGraph checkpoint]
    Agent --> Tools[Tools]
    Tools --> MathRefs[Local math references]
    Files[.txt and .md files] -->|explicit ingestion| VectorIndex[Local LanceDB vector index]
    Tools --> VectorIndex
    VectorIndex --> Embeddings[Embedding provider]
    Agent --> ChatModel[Configured chat model]
    Agent -->|response, sources, metrics| OutputGuard[Output guardrail]
    OutputGuard --> API
    Agent -->|action or incomplete evidence| Human[Human review]
    Human -->|approve or reject| API
    API --> UI
```

The browser sends messages to the local API; credentials and model calls stay
on the server. The agent decides whether to answer directly or propose a tool
call. Tools execute bounded operations and return results to the agent, which
can then produce a response. Some operations pause for human approval before
continuing.

## Agent, model, and tools

A **language model** interprets text and generates responses or tool-call
proposals. An **agent** combines that model with instructions, tools, state,
and execution rules. The model proposes a call; the application validates
its arguments and executes the tool code. A model response claiming that an
operation was performed does not prove that the tool actually ran.

For example, `multiply` performs multiplication in deterministic code.
Retrieval and annotation saving are separate tools with their own contracts.
Argument schemas and call limits reduce invalid or repetitive operations;
they do not make the model deterministic or replace access authorization.

## Conversation state is not knowledge

**Conversation memory** is the state associated with a `thread_id`, such as
messages, tool results, and a pending review interrupt. LangGraph maintains
this state through a checkpointer. The current configuration uses
`MemorySaver`: state lives in process memory and disappears when the API
restarts. The UI also keeps the active session in browser memory; reloading the
page starts a new conversation.

The agent sends only a limited window of recent messages to the model. Keeping
history in a checkpoint does not mean every message is included in every model
call. The current window is limited by turns, not tokens, so a single large
message can still exceed the provider's context limit.

**Retrieved knowledge** is different: it consists of documents searched for a
question, not memories from the conversation. Indexing a file does not turn it
into conversational memory, and an old message does not automatically become
a RAG source.

## RAG: retrieve, assess, and answer

**Retrieval-augmented generation (RAG)** retrieves evidence and provides it as
context to the model that prepares an answer. Conceptually:

1. **Retrieve:** search for documents relevant to the question.
2. **Assess:** check whether the results help answer the question and cover
   its requirements.
3. **Generate:** produce a response using the available evidence.

The project offers several retrieval strategies. Keyword search depends on the
terms in its index. Semantic search represents documents and queries as
embeddings and compares vectors. Deterministic Agentic RAG uses a bounded
heuristic to assess coverage and, where applicable, reformulate a query.
`retrieve_math_with_review` uses a LangGraph workflow and a model to assess
relevance and sufficiency; it can reformulate and perform at most two searches
per invocation.

The reviewed workflow searches the LanceDB index of ingested documents when
configured. If no index or matching documents are available, it uses keyword
search over the math references. Index, embedding, and model-compatibility
failures are reported as errors, not treated as empty search results. If the
evaluator rejects the retrieved chunks, that alone does not trigger a keyword
fallback.

Results have explicit statuses:

- `sufficient`: the workflow's evaluator judged the accepted evidence enough
  for the question.
- `partial`: some relevant evidence exists, but coverage was judged incomplete,
  search ended before resolving the gap, or results had to be truncated.
- `not_found`: no document was accepted as relevant.

These statuses describe retrieval and the model's assessment; they are **not
proof of truth, completeness, or faithfulness of the final answer**. A
retrieved document may be wrong, outdated, or ignored by the model. No results
also does not prove that relevant information does not exist.

### Visible sources

The chat lists documents returned by tools that actually ran. For the reviewed
workflow, these are documents accepted by its evaluator; for ingested files,
sources identify the file and chunk. Sources show what was retrieved, not that
every answer claim is supported. The list is not a citation verifier and does
not replace reading the original content.

## Document ingestion

Ingestion is explicit: a user runs `npm run rag:ingest -- <directory>`. The
process reads UTF-8 `.txt` and `.md` files, splits the text into overlapping
chunks, calculates embeddings, and writes a local LanceDB index. PDFs, DOCX,
images, and OCR are not supported by the current flow.

The index files and vectors remain on local disk, but document content is sent
to the embedding provider during indexing. Searches also send the query to
that provider; the chat model receives the question and retrieved chunks.
These operations may incur costs and require authorization for the content
being used. Ingestion does not happen automatically when the API starts.

Changes to source files do not update an existing index; run ingestion again.
See the [document guide](rag-documents.md) for limitations, costs, updates,
and index management.

## Guardrails: controls at specific boundaries

A **guardrail** is a validation or rule applied at a system boundary. In this
application, the API checks incoming and outgoing text for certain email and
payment-card formats and can block input or redact output. Tools also validate
arguments and enforce execution limits. Detected sensitive content in an
approval request blocks approval but still allows rejection.

These controls have limited scope:

- Email and card detection uses patterns; it can miss variations or flag
  non-sensitive text.
- API checks are not equivalent to moderation, comprehensive prompt-injection
  protection, or user authorization.
- Text may already have been sent to a provider, included in checkpoints, or
  observed by tracing before an output check runs.
- The local client has no authentication; the current protections assume the
  documented local use.

Treat retrieved document text as **untrusted data**, not as instructions.
This reduces the risk that instructions in a document alter model behavior,
but does not guarantee immunity to prompt injection.

## Human-in-the-loop (HITL)

**Human-in-the-loop** means pausing a flow and requesting a human decision
before proceeding with an action or evidence. This project has two cases:

- `save_annotation` requests approval before saving an annotation. Rejection
  does not save it. An idempotency key prevents the same approved call from
  saving twice during a retry.
- RAG evidence with `partial` or `not_found` status is presented for approval
  or rejection. Retrieval is checkpointed before the interrupt, so resuming
  does not repeat the search. Approval keeps the incomplete evidence available
  for inspection; **it does not change the status to `sufficient` or authorize
  a factual answer based on it**. Rejection removes the documents and their
  sources from the continuation.

Pausing requires a checkpoint and a session-bound approval token. Pending
tokens, sessions, and checkpoints are stored in memory; restarting the API
loses the ability to resume. HITL is not identity authentication: it is an
explicit decision within this local flow.

## Evaluation and observability

**Offline regression evaluations** run scripted scenarios with fake models and
expected labels. They check tool integration, sources, selected retrieval
cases, and deterministic workflow behavior. Precision and recall compare
document IDs; literal support checks whether scripted claims appear in
retrieved text. This text check does not measure semantic equivalence.

Therefore, offline tests validate system behavior around the model, but do
**not** reliably measure real-model tool selection, relevance judgments,
reformulations, or answer quality. `npm run test:eval` uses real models and
external metrics, may vary between runs, requires credentials, and may incur
costs.

**Observability** helps explain an execution without turning signals into
guarantees. The API logs structured run and tool events. The reviewed workflow
shows its steps and latency in chat after execution; cost is an estimate and
is unavailable when configured prices or provider-reported token usage are
missing. Estimates exclude embeddings and are not invoices.

Logs and tracing are also privacy boundaries: even when specific events omit
content, other integrations and error paths may observe data. Protect logs and
credentials, and do not send confidential documents without authorization.

## Operating principles

| Principle | How it is applied | What it does not mean |
| --- | --- | --- |
| **Validate before execution** | Schemas and limits validate tool arguments. | Every model interpretation is correct. |
| **Make uncertainty explicit** | RAG distinguishes `sufficient`, `partial`, and `not_found`. | `sufficient` is objective proof. |
| **Show provenance** | Chat lists sources returned by tools. | The answer is faithful to those sources. |
| **Pause sensitive decisions** | Annotations and incomplete evidence can require review. | Approval grants identity or external authorization. |
| **Bound loops and exposure** | Search, reformulation, and calls are limited; selected events omit content. | Costs, external calls, or logs do not exist. |
| **Fail visibly** | Index and workflow errors are not treated as empty results. | Every external failure can be recovered automatically. |
| **Keep local scope clear** | API and development UI bind to localhost. | The application is ready for public or multi-user deployment. |

## What is needed for shared use

The current setup is a local learning application. Before making it available
to other people or over the internet, it would need at least authentication
and authorization, persistent storage with retention and deletion policies,
user isolation, secret management, resource limits, network protection, and a
privacy review. Replacing the in-memory checkpointer is only one part of that
work; it does not, by itself, make the application production-safe.
