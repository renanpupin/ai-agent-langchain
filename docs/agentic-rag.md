# Bounded retrieval and reformulation

The opt-in `retrieve_math_agentically` tool searches the local keyword index,
evaluates coverage and, if needed, searches once more with a reformulated query.
The existing keyword, embedding and LanceDB tools remain unchanged, so their
behavior can be compared directly.

For recognized descriptions of the distributive, commutative or associative
property, the evaluator requires a retrieved document for each recognized
property, discards unrelated results, and deduplicates results from the two
attempts. For other queries, any retrieved document is considered sufficient.
This is a deterministic coverage heuristic, not a model-based relevance judge
or a guarantee that the question is fully answered. Unsupported wording and
mixed questions can be misclassified.

If coverage is insufficient, the tool uses canonical property keywords for
recognized phrases, or removes common question words for other queries. It
skips empty or unchanged reformulations and makes at most two keyword searches.
It does not use a model or embeddings for this evaluation, switch backends, or
retry errors. If coverage is still incomplete, it returns the no-match message
rather than presenting a partial set as complete. No-match therefore means
no usable complete set was returned, not that no related document exists.

The agent can choose this tool when the user requests agentic RAG or an
evaluated retry. Its returned documents appear in the chat's source list.
`node --import tsx --test tests/agentic-rag.test.ts` exercises the bound,
coverage, reformulation, and agent integration without external services.

## LangGraph with model-based relevance assessment

`retrieve_math_with_review` is a separate tool. Its responsibilities are split
across `src/agent/rag/`: `workflow.ts` defines the graph and its limits,
`model-adapters.ts` handles prompts and structured model calls, `types.ts`
defines its contract, and `config.ts` isolates nested execution configuration.
The tool adapter connects the retriever, evaluator and reformulator. It searches
the ingested document index when configured and falls back to math keywords if
there is no index or no matching chunk; search errors are not hidden. See
[document RAG configuration](rag-documentos.md) for privacy and fallback details.

The graph searches, evaluates previously unseen documents against the original
question, and either finishes or asks the model to reformulate once. A first
empty search also allows one reformulation. A repeated query, a second search
with no new documents, sufficient evidence, or the two-search limit stops the
workflow. The evaluator's Zod-validated assessments must cover every submitted
document ID exactly once; malformed or inconsistent output fails explicitly.
Only documents assessed relevant are returned, with `sufficient`, `partial`,
or `not_found` status. If results need truncating, status is `partial`.
Incomplete results pause for [human review](human-in-the-loop.md#reviewing-incomplete-agentic-rag-evidence);
rejection removes the documents, while approval does not change the status.

The tool reports its status and documents to the agent; the web UI lists only
those returned documents as sources. A `rag.workflow_finished` terminal event
reports node names, status, stop reason and search count without query or
document text. The check is an LLM judgment, not a proof of relevance, and the
agent's final answer can still be wrong or ignore the returned status.

The graph also emits the LangChain custom event `rag.step_finished` after each
search, evaluation or reformulation node, including failed nodes. Its payload
contains only `step` (`search`, `evaluate`, `reformulate`), the 1-based search
`attempt` (reformulation uses the preceding attempt), `outcome` (`completed` or
`failed`), `durationMs`, `modelCalls`, `measuredModelCalls`, and
`estimatedCostUsd`. It excludes queries, documents, model output and error
messages. Evaluation with no new documents is still a completed node with no
model call. Model costs are estimates from configured prices and complete
provider-reported token usage; they are `null` when unavailable, including for
steps with no model calls. Embedding and other non-model costs are not included.

Chat and review responses optionally include `ragSteps`, an ordered array of
these payloads for the current execution only; existing response fields and
events remain unchanged. The chat displays them after the response, not as a
live stream. If the request itself fails, the error response does not include
steps. The deterministic
`retrieve_math_agentically` tool above does not emit these graph events.

Each invocation makes at most two evaluator calls and one reformulation model
call (plus the outer agent's calls). The evaluator does not run when a search
has no new documents. The model-call guardrail counts only calls by the outer
agent; the workflow's internal calls have their own bounded count and are
included in usage metrics if the provider reports usage. Both use the same
configured model and pricing assumptions. These calls send the question and
retrieved content to the provider. The API's boundary guardrails and tracing
limitations described in the README still apply.

Run `node --import tsx --test tests/rag-workflow.test.ts tests/reviewed-retrieval.test.ts`
for offline checks with scripted models. These do not measure real-model
judgment quality; live model calls may vary and incur cost.

## Offline regression evaluation

`npm run test:regression` (also included in `npm test`) runs the Agentic RAG
regressions in `tests/rag-regression.eval.test.ts`. They exercise the real
keyword corpus, graph, reviewed retrieval tool and source collection with
hand-labeled questions, expected document IDs and answer claims. Cases cover a
direct hit, reformulation, evidence accumulated across searches, irrelevant
results, partial evidence and an unsupported question.

Each case reports set-based raw and returned-document precision and recall:
precision is relevant unique IDs divided by returned unique IDs; recall is
found relevant IDs divided by expected relevant IDs. Empty results have
precision 1 (no false positives); recall is not applicable when no relevant
document exists and is printed as `null`. Tests also assert exact source IDs,
status, stop reason and search count.

For sufficient cases, scripted answer claims are checked for expected-claim
coverage and literal support in returned document text. Literal faithfulness is
the fraction of scripted claims appearing as case-insensitive, whitespace-
normalized substrings in at least one returned document; coverage uses the
same matching against the scripted answer. No answer-quality score is assigned
to partial or unsupported cases. Negative controls verify these metrics detect
missing documents and unsupported claims.

These are deterministic wiring and corpus regressions: relevance labels,
reformulations and answers are scripted, and the relevance evaluator uses the
gold labels. They do **not** measure a real model's tool choice, relevance
judgment, reformulation, final answer, semantic entailment or hallucinations
outside the explicitly supplied claims. Existing `npm run test:eval` uses live
models and may require credentials and incur cost; its current RAG cases do
not evaluate this reviewed workflow.
