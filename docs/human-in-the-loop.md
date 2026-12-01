# Human-in-the-loop annotation saving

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
