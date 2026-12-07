# Human-in-the-loop annotation saving

## Reviewing incomplete Agentic RAG evidence

The reviewed retrieval can be wrapped with `createHumanReviewedRagRunner` in
`src/agent/rag/human-review.ts`. Call the returned function inside the
checkpointed agent tool with the query and `runtime.toolCallId`. The wrapper
runs retrieval as a checkpointed task and raises a real LangGraph interrupt
when the workflow returns `partial` or `not_found`; `sufficient` proceeds
without review. Retrieval is not repeated on resume, so the human reviews the
same result the agent receives. The interrupt carries
`{kind: "rag_evidence_review", toolCallId, status, documents}`; only
`{type: "approve"}` and `{type: "reject"}` are valid resume decisions.
Each review document is projected to `id`, `content`, optional `title`,
`source`, and one-based `chunk`; unrelated metadata is not exposed.

The existing session-bound, one-use `/api/review` approval token is used for
both annotation and evidence review. The UI shows the status and evidence
before the decision. Sensitive content in any evidence field is redacted and
blocks approval; rejection remains available. The tool must serialize only the
returned result's status, documents and search count after the wrapper
returns. Rejection removes the documents and sources; approval retains them but
does not change `partial` or `not_found` to `sufficient`.

For incomplete evidence, the API returns a conservative fixed response after
the decision rather than trusting the model to describe sufficiency or
rejection correctly. A rejection also suppresses returned sources, including
across subsequent approval interrupts in the same turn. This means approving
an incomplete result does not itself produce a substantive answer. Evidence
and raw errors are not written to the API's error logs.

## Annotation saving

The `save_annotation` tool is a simulated write: it stores an annotation in the
process-local `AnnotationStore`, scoped by the LangGraph `thread_id`. The tool
validates trimmed text (1-1000 characters) and uses the tool-call ID as an
idempotency key.

`humanInTheLoopMiddleware` is configured in `src/agent/create-agent.ts` in
`per_call` mode. Only `save_annotation` is paused, with approve/reject decisions
allowed. Before approval the tool handler has not run, so the annotation store
is unchanged. The server validates the interrupt and keeps a one-time approval
token in that session. The UI posts that token to `/api/review`; the server then
resumes the same checkpoint using the same session ID as `thread_id`. Rejecting
resumes the model with a rejection result but never writes an annotation.

Agent runs also apply guardrails: at most 5 model calls and 6 tool calls per
run. Proposed model/tool calls count toward those limits before HITL review, so
an approved action can execute even if the subsequent model call hits the model
limit. In that case the server returns a partial result that explicitly says
the annotation was saved and the UI clears the approval prompt; it does not
report a failed save or invite the user to approve the same action again.

Annotation writes use `(thread_id, tool_call_id)` as an idempotency key.
Replaying the same approved tool call with the same text returns the existing
annotation; reusing the key with different text fails. The integration tests
cover replaying the same call through approval twice and assert that only one
annotation exists. Idempotency protects retries from duplicate writes, but
does not roll back an already-saved annotation when later response generation
fails.

The agent raises its LangGraph `recursionLimit` to 100 so the configured
5-model-call guardrail, rather than LangGraph's default superstep ceiling,
stops deterministic tool loops first.

The session map, pending approval tokens, `MemorySaver` checkpoints, and
annotation store are all in memory. They isolate sessions within the running
process but do not survive a server restart and are not a persistent storage or
authentication system.

The default test command includes the guardrail and HITL integration tests:

```sh
npm test
```

The UI can be run with `npm run ui:api` and `npm run ui:dev` in separate
terminals. The API binds to `127.0.0.1:3001`.
