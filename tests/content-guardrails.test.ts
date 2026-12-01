import assert from "node:assert/strict";
import {test} from "node:test";
import {AIMessage} from "@langchain/core/messages";
import {FakeListChatModel} from "@langchain/core/utils/testing";

import {createMathAgent} from "../src/agent/create-agent.js";
import {getAgentOutcome} from "../src/server/agent-review.js";
import {createChatServer} from "../src/server/api.js";
import {detectSensitiveContent, redactSensitiveContent} from "../src/server/content-guardrails.js";
import {FakeMathEmbeddings} from "./fake-embeddings.js";

test("guardrail preserves ordinary text and redacts multiple detected values", () => {
    assert.deepEqual(detectSensitiveContent("8 times 6 is 48"), []);
    assert.deepEqual(redactSensitiveContent("8 times 6 is 48"), {text: "8 times 6 is 48", types: []});
    const result = redactSensitiveContent("a@example.com, b@example.com; 4111-1111-1111-1111");
    assert.deepEqual(result.types, ["email", "credit_card"]);
    assert.equal(result.text, "[REDACTED_EMAIL], [REDACTED_EMAIL]; [REDACTED_CREDIT_CARD]");
    assert.deepEqual(detectSensitiveContent("4111 1111 1111 1112"), []);
});

test("API redacts structured model output from a real agent invocation", async t => {
    class BlockModel extends FakeListChatModel {
        override bindTools(): this { return this; }
        override async _generate() {
            const message = new AIMessage({content: [{type: "text", text: "Contact test@example.com."}]});
            return {generations: [{message, text: message.text}]};
        }
    }
    const agent = createMathAgent(new BlockModel({responses: ["unused"]}), new FakeMathEmbeddings());
    const server = createChatServer(async (message, sessionId) => getAgentOutcome(await agent.invoke(
        {messages: [{role: "user", content: message}]},
        {configurable: {thread_id: sessionId}},
    )));
    const url = await server.listen({port: 0, host: "127.0.0.1"});
    t.after(() => server.close());
    const post = (path: string, body: unknown) => fetch(`${url}${path}`, {
        method: "POST", headers: {"content-type": "application/json"}, body: JSON.stringify(body),
    });
    const {sessionId} = await (await post("/api/sessions", {})).json();
    const answer = await (await post("/api/chat", {sessionId, message: "Show contact details"})).json();
    assert.match(answer.answer, /\[REDACTED_EMAIL\]/);
    assert.doesNotMatch(JSON.stringify(answer), /test@example\.com/);
});

test("API redacts a partial review outcome without changing the saved status", async t => {
    const server = createChatServer(
        async () => ({
            kind: "approval", interruptId: "i", toolCallId: "t", toolName: "save_annotation",
            args: {annotation: "safe note"}, description: "Review",
        }),
        async () => ({kind: "partial", saved: true, message: "Saved. Contact test@example.com."}),
    );
    const url = await server.listen({port: 0, host: "127.0.0.1"});
    t.after(() => server.close());
    const post = (path: string, body: unknown) => fetch(`${url}${path}`, {
        method: "POST", headers: {"content-type": "application/json"}, body: JSON.stringify(body),
    });
    const {sessionId} = await (await post("/api/sessions", {})).json();
    const {approval} = await (await post("/api/chat", {sessionId, message: "save"})).json();
    const result = await (await post("/api/review", {sessionId, approvalId: approval.approvalId, decision: "approve"})).json();
    assert.equal(result.partial.saved, true);
    assert.match(result.partial.message, /\[REDACTED_EMAIL\]/);
    assert.doesNotMatch(JSON.stringify(result), /test@example\.com/);
});
