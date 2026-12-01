import assert from "node:assert/strict";
import {randomUUID} from "node:crypto";
import {rm} from "node:fs/promises";
import {test} from "node:test";
import {AIMessage} from "@langchain/core/messages";
import {FakeListChatModel} from "@langchain/core/utils/testing";

import {createMathAgent} from "../src/agent/create-agent.js";
import {AnnotationStore} from "../src/agent/annotations/store.js";
import {createChatServer} from "../src/server/api.js";
import {createChatHandlers} from "../src/server/chat-handlers.js";
import {FakeMathEmbeddings} from "./fake-embeddings.js";

type Call = {name: string; args: Record<string, unknown>; id: string; type: "tool_call"};
const call = (name: string, query: string, id: string): Call => ({name, args: {query}, id, type: "tool_call"});

class ScriptedModel extends FakeListChatModel {
    private index = 0;
    constructor(private readonly script: Array<string | Call[]>) {
        super({responses: ["unused"]});
    }
    override bindTools(): this { return this; }
    override async _generate() {
        const next = this.script[this.index++];
        if (next === undefined) throw new Error("Unexpected model call");
        const message = typeof next === "string" ? new AIMessage(next) : new AIMessage({content: "", tool_calls: next});
        return {generations: [{message, text: ""}]};
    }
}

function setup(script: Array<string | Call[]>, path: string) {
    const annotations = new AnnotationStore();
    const agent = createMathAgent(new ScriptedModel(script), new FakeMathEmbeddings(), {path, embeddingModelId: "source-test"}, annotations);
    const {chat, review} = createChatHandlers(agent, annotations);
    const server = createChatServer(chat, review);
    const post = async (url: string, payload: object) => {
        const result = await server.inject({method: "POST", url, headers: {host: "localhost"}, payload});
        assert.equal(result.statusCode, 200);
        return result.json();
    };
    const session = async () => {
        const response = await server.inject({method: "POST", url: "/api/sessions", headers: {host: "localhost"}, payload: {}});
        assert.equal(response.statusCode, 201);
        return response.json().sessionId as string;
    };
    return {server, post, session};
}

const expected = [{id: "distributive-property", title: "Distributive property"}];

for (const tool of ["retrieve_math_knowledge", "retrieve_math_semantically", "retrieve_math_from_lancedb"]) {
    test(`${tool} exposes only documents retrieved in the current request`, async t => {
        const path = `.test-sources-${randomUUID()}`;
        const app = setup([
            [call(tool, "distributive property", "first")],
            "Distributive property and invented source",
            "I mention Distributive property without searching.",
            [call(tool, "prime number", "empty")],
            "No matching documents; invented source.",
        ], path);
        t.after(async () => { await app.server.close(); await rm(path, {recursive: true, force: true}); });
        const sessionId = await app.session();
        const first = await app.post("/api/chat", {sessionId, message: "first"});
        assert.deepEqual(first.sources, expected);
        assert.doesNotMatch(JSON.stringify(first.sources), /query|content|invented/);
        const next = await app.post("/api/chat", {sessionId, message: "second"});
        assert.equal(next.sources, undefined);
        const empty = await app.post("/api/chat", {sessionId, message: "third"});
        assert.equal(empty.sources, undefined);
    });
}

test("multiple actual retrievals are deduplicated and results do not leak across sessions", async t => {
    const path = `.test-sources-${randomUUID()}`;
    const app = setup([
        [call("retrieve_math_knowledge", "distributive", "one"), call("retrieve_math_semantically", "distributive property", "two")],
        "answer",
        "distributive property without a retrieval",
    ], path);
    t.after(async () => { await app.server.close(); await rm(path, {recursive: true, force: true}); });
    const first = await app.session();
    const second = await app.session();
    assert.deepEqual((await app.post("/api/chat", {sessionId: first, message: "first"})).sources, expected);
    assert.equal((await app.post("/api/chat", {sessionId: second, message: "second"})).sources, undefined);
});

for (const decision of ["approve", "reject"] as const) {
    test(`approval ${decision} reports sources from the resumed execution, not checkpoint history`, async t => {
        const path = `.test-sources-${randomUUID()}`;
        const app = setup([
            [call("retrieve_math_knowledge", "distributive", "before")],
            [{name: "save_annotation", args: {annotation: "safe note"}, id: "save", type: "tool_call"}],
            [call("retrieve_math_knowledge", "commutative", "after")],
            "review complete",
            "final response",
        ], path);
        t.after(async () => { await app.server.close(); await rm(path, {recursive: true, force: true}); });
        const sessionId = await app.session();
        const initial = await app.post("/api/chat", {sessionId, message: "save"});
        assert.deepEqual(initial.sources, expected);
        assert.ok(initial.approval.approvalId);
        const review = await app.post("/api/review", {sessionId, approvalId: initial.approval.approvalId, decision});
        assert.equal(review.answer, "review complete");
        assert.deepEqual(review.sources, [{id: "commutative-property", title: "Commutative property"}]);
        assert.equal((await app.post("/api/chat", {sessionId, message: "continue"})).sources, undefined);
    });
}

test("review without a retrieval does not repeat the pre-approval source", async t => {
    const path = `.test-sources-${randomUUID()}`;
    const app = setup([
        [call("retrieve_math_knowledge", "distributive", "before")],
        [{name: "save_annotation", args: {annotation: "safe note"}, id: "save", type: "tool_call"}],
        "review complete",
    ], path);
    t.after(async () => { await app.server.close(); await rm(path, {recursive: true, force: true}); });
    const sessionId = await app.session();
    const initial = await app.post("/api/chat", {sessionId, message: "save"});
    assert.deepEqual(initial.sources, expected);
    const review = await app.post("/api/review", {sessionId, approvalId: initial.approval.approvalId, decision: "approve"});
    assert.equal(review.sources, undefined);
});

test("source metadata passes the output guardrail", async t => {
    const server = createChatServer(async () => ({
        kind: "answer", answer: "safe",
        sources: [{id: "safe", title: "Contact test@example.com"}],
    }));
    t.after(() => server.close());
    const session = await server.inject({method: "POST", url: "/api/sessions", headers: {host: "localhost"}});
    const response = await server.inject({
        method: "POST", url: "/api/chat", headers: {host: "localhost"},
        payload: {sessionId: session.json().sessionId, message: "hello"},
    });
    assert.equal(response.statusCode, 200);
    assert.match(response.json().sources[0].title, /\[REDACTED_EMAIL\]/);
    assert.doesNotMatch(response.body, /test@example\.com/);
});
