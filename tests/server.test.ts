import assert from "node:assert/strict";
import {test} from "node:test";
import {AIMessage, HumanMessage} from "@langchain/core/messages";

import {createChatServer} from "../src/server/api.js";
import {getAgentAnswer} from "../src/server/agent-response.js";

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
