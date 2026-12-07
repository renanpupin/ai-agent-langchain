import assert from "node:assert/strict";
import {test} from "node:test";
import {AIMessage, HumanMessage} from "@langchain/core/messages";

import {createChatServer} from "../src/server/api.js";
import {getAgentAnswer} from "../src/server/agent-response.js";
import {DocumentIndexError} from "../src/agent/knowledge/document-errors.js";
import {RagWorkflowError} from "../src/agent/rag/types.js";

test("extracts text from string and content-block responses", () => {
    assert.equal(getAgentAnswer([new AIMessage("48")]), "48");
    assert.equal(getAgentAnswer([new AIMessage({content: [{type: "text", text: "48"}]})]), "48");
    assert.throws(() => getAgentAnswer([new HumanMessage("hello")]), /no text answer/);
    assert.throws(() => getAgentAnswer([new AIMessage({content: []})]), /no text answer/);
});

test("chat sessions maintain their own thread and reject invalid requests", async t => {
    const calls: string[] = [];
    const server = createChatServer(async (message, sessionId) => {
        calls.push(sessionId);
        return `answer: ${message}`;
    });

    const url = await server.listen({port: 0, host: "127.0.0.1"});
    t.after(() => server.close());
    const post = (path: string, data: unknown, headers: Record<string, string> = {}) => fetch(`${url}${path}`, {
        method: "POST",
        headers: {"content-type": "application/json", ...headers},
        body: JSON.stringify(data),
    });
    const session = await post("/api/sessions", {});
    assert.equal(session.status, 201);
    const {sessionId} = await session.json();
    assert.equal((await post("/api/chat", {sessionId, message: "one"})).status, 200);
    assert.equal((await post("/api/chat", {sessionId, message: "two"})).status, 200);
    assert.deepEqual(calls, [sessionId, sessionId]);
    assert.equal((await post("/api/chat", {sessionId, message: ""})).status, 400);
    assert.equal((await post("/api/chat", {sessionId, message: "x".repeat(20_000)})).status, 413);
    assert.equal((await post("/api/chat", {sessionId, message: "x"}, {origin: "https://example.com"})).status, 403);
    assert.equal((await post("/api/chat", {sessionId: "00000000-0000-4000-8000-000000000000", message: "x"})).status, 404);
});

test("overlapping messages in one session are rejected", async t => {
    let release!: () => void;
    const waiting = new Promise<void>(resolve => { release = resolve; });
    let started!: () => void;
    const running = new Promise<void>(resolve => { started = resolve; });
    const server = createChatServer(async () => {
        started();
        await waiting;
        return "done";
    });
    const url = await server.listen({port: 0, host: "127.0.0.1"});
    t.after(() => server.close());
    const post = (path: string, data: unknown) => fetch(`${url}${path}`, {
        method: "POST",
        headers: {"content-type": "application/json"},
        body: JSON.stringify(data),
    });
    const {sessionId} = await (await post("/api/sessions", {})).json();
    const first = post("/api/chat", {sessionId, message: "one"});
    await running;
    try {
        assert.equal((await post("/api/chat", {sessionId, message: "two"})).status, 409);
    } finally {
        release();
    }
    assert.equal((await first).status, 200);
});

test("approvals are session-bound, single-use, and resume the matching turn", async t => {
    const reviewed: Array<[string, string, string]> = [];
    const server = createChatServer(
        async (_message, sessionId) => ({
            kind: "approval",
            interruptId: `interrupt-${sessionId}`,
            toolCallId: `tool-call-${sessionId}`,
            toolName: "save_annotation",
            args: {annotation: "Keep this result"},
            description: "Review before saving",
        }),
        async (sessionId, approval, decision) => {
            reviewed.push([sessionId, approval.interruptId, decision]);
            return {kind: "answer", answer: `${decision} complete`};
        },
    );
    const url = await server.listen({port: 0, host: "127.0.0.1"});
    t.after(() => server.close());
    const post = (path: string, data: unknown) => fetch(`${url}${path}`, {
        method: "POST",
        headers: {"content-type": "application/json"},
        body: JSON.stringify(data),
    });
    const first = await (await post("/api/sessions", {})).json();
    const second = await (await post("/api/sessions", {})).json();
    const pending = await (await post("/api/chat", {sessionId: first.sessionId, message: "save an annotation"})).json();
    assert.ok(pending.approval.approvalId);
    assert.equal((await post("/api/chat", {sessionId: first.sessionId, message: "another turn"})).status, 409);

    const crossSession = await post("/api/review", {
        sessionId: second.sessionId,
        approvalId: pending.approval.approvalId,
        decision: "approve",
    });
    assert.equal(crossSession.status, 409);
    assert.equal((await post("/api/review", {
        sessionId: first.sessionId,
        approvalId: pending.approval.approvalId,
        decision: "ignore",
    })).status, 400);

    const result = await post("/api/review", {
        sessionId: first.sessionId,
        approvalId: pending.approval.approvalId,
        decision: "approve",
    });
    assert.deepEqual(await result.json(), {answer: "approve complete"});
    assert.deepEqual(reviewed, [[first.sessionId, `interrupt-${first.sessionId}`, "approve"]]);
    assert.equal((await post("/api/review", {
        sessionId: first.sessionId,
        approvalId: pending.approval.approvalId,
        decision: "approve",
    })).status, 409);
});

test("review API reports an already-saved side effect when response generation is partial", async t => {
    const server = createChatServer(
        async () => ({
            kind: "approval",
            interruptId: "interrupt-1",
            toolCallId: "tool-call-1",
            toolName: "save_annotation",
            args: {annotation: "Keep this result"},
            description: "Review before saving",
        }),
        async () => ({
            kind: "partial",
            saved: true,
            message: "Annotation saved, but the agent could not complete its response. The saved annotation was kept.",
        }),
    );
    const url = await server.listen({port: 0, host: "127.0.0.1"});
    t.after(() => server.close());
    const post = (path: string, data: unknown) => fetch(`${url}${path}`, {
        method: "POST",
        headers: {"content-type": "application/json"},
        body: JSON.stringify(data),
    });

    const {sessionId} = await (await post("/api/sessions", {})).json();
    const {approval} = await (await post("/api/chat", {sessionId, message: "save it"})).json();
    const response = await post("/api/review", {sessionId, approvalId: approval.approvalId, decision: "approve"});
    assert.deepEqual(await response.json(), {
        partial: {
            saved: true,
            message: "Annotation saved, but the agent could not complete its response. The saved annotation was kept.",
        },
    });
    assert.equal((await post("/api/chat", {sessionId, message: "continue"})).status, 200);
});

test("review failures expose safe structured diagnostics, not raw errors", async t => {
        const secret = "private-user@example.com /private/path";
        const server = createChatServer(async () => ({
            kind: "approval", interruptId: "i", toolCallId: "call", toolName: "save_annotation",
            args: {annotation: "note"}, description: "review",
        }), async () => {
            throw new RagWorkflowError("search", secret, {
                cause: new DocumentIndexError("embed_query", {cause: new Error(secret)}),
            });
        });
        t.after(() => server.close());
        const request = (url: string, payload: object) =>
            server.inject({method: "POST", url, headers: {host: "localhost"}, payload});
        const {sessionId} = (await request("/api/sessions", {})).json();
        const {approval} = (await request("/api/chat", {sessionId, message: "save"})).json();
        const original = console.error;
        const logs: string[] = [];
        console.error = (...args: unknown[]) => { logs.push(args.join(" ")); };
        try {
            const response = await request("/api/review", {sessionId, approvalId: approval.approvalId, decision: "reject"});
            const body = response.json();
            assert.equal(response.statusCode, 500);
            assert.equal(body.code, "document_index");
            assert.equal(body.stage, "embed_query");
            assert.ok(logs.some(log => {
                const event = JSON.parse(log);
                return event.operation === "review" && event.reference === body.reference && event.ragStep === "search";
            }));
            assert.doesNotMatch(JSON.stringify({body, logs}), /private-user|private\/path/);
        } finally {
            console.error = original;
        }
});

test("input guardrail blocks detected emails and cards before invoking the agent", async t => {
    const calls: string[] = [];
    const server = createChatServer(async message => {
        calls.push(message);
        return "ok";
    });
    const url = await server.listen({port: 0, host: "127.0.0.1"});
    t.after(() => server.close());
    const post = (path: string, data: unknown) => fetch(`${url}${path}`, {
        method: "POST",
        headers: {"content-type": "application/json"},
        body: JSON.stringify(data),
    });
    const {sessionId} = await (await post("/api/sessions", {})).json();
    for (const message of ["email me at test@example.com", "card 4111 1111 1111 1111"]) {
        const response = await post("/api/chat", {sessionId, message});
        assert.equal(response.status, 422);
        assert.match((await response.json()).error, /input guardrail/);
    }
    assert.deepEqual(calls, []);
    assert.equal((await post("/api/chat", {sessionId, message: "What is 8 times 6?"})).status, 200);
    assert.deepEqual(calls, ["What is 8 times 6?"]);
});

test("output guardrail redacts answer and review response without exposing detected values", async t => {
    const server = createChatServer(
        async message => message === "save"
            ? {
                kind: "approval",
                interruptId: "interrupt-1",
                toolCallId: "tool-1",
                toolName: "save_annotation",
                args: {annotation: "safe note"},
                description: "Review this note",
            }
            : {kind: "answer", answer: "Contact test@example.com or card 4111 1111 1111 1111."},
        async () => ({kind: "answer", answer: "Contact review@example.com."}),
    );
    const url = await server.listen({port: 0, host: "127.0.0.1"});
    t.after(() => server.close());
    const post = (path: string, data: unknown) => fetch(`${url}${path}`, {
        method: "POST", headers: {"content-type": "application/json"}, body: JSON.stringify(data),
    });
    const {sessionId} = await (await post("/api/sessions", {})).json();
    const answer = await (await post("/api/chat", {sessionId, message: "hello"})).json();
    assert.match(answer.answer, /Guardrail.*redacted/);
    assert.match(answer.answer, /\[REDACTED_EMAIL\]/);
    assert.match(answer.answer, /\[REDACTED_CREDIT_CARD\]/);
    assert.doesNotMatch(JSON.stringify(answer), /test@example\.com|4111/);
    const {approval} = await (await post("/api/chat", {sessionId, message: "save"})).json();
    const review = await (await post("/api/review", {sessionId, approvalId: approval.approvalId, decision: "approve"})).json();
    assert.match(review.answer, /\[REDACTED_EMAIL\]/);
    assert.doesNotMatch(JSON.stringify(review), /review@example\.com/);
});

test("sensitive approval content is redacted and can only be rejected", async t => {
    const decisions: string[] = [];
    const server = createChatServer(
        async () => ({
            kind: "approval", interruptId: "i", toolCallId: "t", toolName: "save_annotation",
            args: {annotation: "Send to test@example.com"},
            description: "Review note",
        }),
        async (_session, approval, decision) => {
            decisions.push(decision);
            assert.equal(approval.args.annotation, "Send to test@example.com");
            return {kind: "answer", answer: "Rejected."};
        },
    );
    const url = await server.listen({port: 0, host: "127.0.0.1"});
    t.after(() => server.close());
    const post = (path: string, data: unknown) => fetch(`${url}${path}`, {
        method: "POST", headers: {"content-type": "application/json"}, body: JSON.stringify(data),
    });
    const {sessionId} = await (await post("/api/sessions", {})).json();
    const {approval} = await (await post("/api/chat", {sessionId, message: "save note"})).json();
    assert.equal(approval.blockedByGuardrail, true);
    assert.match(approval.args.annotation, /\[REDACTED_EMAIL\]/);
    assert.doesNotMatch(JSON.stringify(approval), /test@example\.com/);
    assert.equal((await post("/api/review", {sessionId, approvalId: approval.approvalId, decision: "approve"})).status, 422);
    assert.deepEqual(decisions, []);
    assert.equal((await post("/api/review", {sessionId, approvalId: approval.approvalId, decision: "reject"})).status, 200);
    assert.deepEqual(decisions, ["reject"]);
    assert.equal((await post("/api/review", {sessionId, approvalId: approval.approvalId, decision: "reject"})).status, 409);
});
