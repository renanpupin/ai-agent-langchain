import assert from "node:assert/strict";
import {test} from "node:test";
import {Annotation, Command, END, MemorySaver, START, StateGraph} from "@langchain/langgraph";
import {AIMessage, type BaseMessage} from "@langchain/core/messages";
import {FakeListChatModel} from "@langchain/core/utils/testing";
import type {ToolRuntime} from "@langchain/core/tools";
import {createAgent, tool} from "langchain";
import * as z from "zod";

import {createHumanReviewedRagRunner, ragReviewInterruptSchema, RAG_REVIEW_KIND} from "../src/agent/rag/human-review.js";
import {createReviewedRetrievalTool} from "../src/agent/tools/retrieve-math-with-review.js";
import type {RagStatus, RagWorkflowResult} from "../src/agent/rag/types.js";
import type {MathAgent} from "../src/agent/create-agent.js";
import {AnnotationStore} from "../src/agent/annotations/store.js";
import {getAgentOutcome, resumeAgentReview} from "../src/server/agent-review.js";
import {createChatServer} from "../src/server/api.js";
import {createChatHandlers} from "../src/server/chat-handlers.js";

function fixture(status: RagStatus): RagWorkflowResult {
    return {
        status, stopReason: status === "sufficient" ? "sufficient" : "max_searches",
        question: "question", documents: status === "not_found" ? [] : [
            {id: "doc-1", title: "Evidence", content: "Relevant but incomplete evidence", source: "source-1"},
        ],
        sources: status === "not_found" ? [] : ["source-1"],
        queries: ["question"], searches: 1, trace: [],
    };
}

for (const status of ["partial", "not_found"] as const) {
    for (const decision of ["approve", "reject"] as const) {
        test(`real graph interrupts ${status}, then ${decision} without repeating retrieval`, async () => {
            let calls = 0;
            const result = fixture(status);
            const run = createHumanReviewedRagRunner(async () => { calls++; return result; });
            const State = Annotation.Root({output: Annotation<Awaited<ReturnType<typeof run>>>()});
            const graph = new StateGraph(State)
                .addNode("review", async () => ({output: await run("question", "call-1")}))
                .addEdge(START, "review")
                .addEdge("review", END)
                .compile({checkpointer: new MemorySaver()});
            const config = {configurable: {thread_id: `${status}-${decision}`}};
            const paused = await graph.invoke({}, config);
            assert.equal(calls, 1);
            const pending = (paused as typeof paused & {
                __interrupt__?: Array<{id?: string; value: unknown}>;
            }).__interrupt__?.[0];
            assert.ok(pending?.id);
            assert.deepEqual(pending.value, {kind: RAG_REVIEW_KIND, toolCallId: "call-1", status, documents: result.documents});
            assert.equal(paused.output, undefined);
            const resumed = await graph.invoke(new Command({resume: {[pending.id]: {type: decision}}}), config);
            assert.equal(calls, 1);
            assert.equal(resumed.output.decision, decision);
            assert.equal(resumed.output.result.status, status);
            assert.deepEqual(resumed.output.result.documents, decision === "approve" ? result.documents : []);
            assert.deepEqual(resumed.output.result.sources, decision === "approve" ? result.sources : []);
        });
    }
}

test("sufficient evidence does not require human review", async () => {
    let threadId: unknown;
    const run = createHumanReviewedRagRunner(async (_query, config) => {
        threadId = config?.configurable?.thread_id;
        return fixture("sufficient");
    });
    const State = Annotation.Root({output: Annotation<Awaited<ReturnType<typeof run>>>()});
    const graph = new StateGraph(State)
        .addNode("review", async () => ({output: await run("question", "call-1")}))
        .addEdge(START, "review")
        .addEdge("review", END)
        .compile({checkpointer: new MemorySaver()});
    const output = await graph.invoke({}, {configurable: {thread_id: "sufficient"}});
    assert.equal((output as typeof output & {__interrupt__?: unknown}).__interrupt__, undefined);
    assert.equal(output.output.result.status, "sufficient");
    assert.equal(output.output.decision, undefined);
    assert.equal(threadId, "sufficient");
});

test("review payload projects allowed document fields and validates chunk", async () => {
    const result = fixture("partial");
    result.documents = [{id: "doc", content: "evidence", source: "guide.md", chunk: 2, secretMetadata: "must not appear"} as RagWorkflowResult["documents"][number]];
    const run = createHumanReviewedRagRunner(async () => result);
    const State = Annotation.Root({output: Annotation<Awaited<ReturnType<typeof run>>>()});
    const graph = new StateGraph(State)
        .addNode("review", async () => ({output: await run("question", "call")}))
        .addEdge(START, "review").addEdge("review", END)
        .compile({checkpointer: new MemorySaver()});
    const output = await graph.invoke({}, {configurable: {thread_id: "projection"}});
    const pending = (output as typeof output & {__interrupt__?: Array<{value: unknown}>}).__interrupt__?.[0];
    assert.deepEqual(pending?.value, {
        kind: RAG_REVIEW_KIND, toolCallId: "call", status: "partial",
        documents: [{id: "doc", content: "evidence", source: "guide.md", chunk: 2}],
    });
    assert.equal(ragReviewInterruptSchema.safeParse({
        kind: RAG_REVIEW_KIND, toolCallId: "call", status: "partial",
        documents: [{id: "doc", content: "evidence", chunk: 0}],
    }).success, false);
});

class RetrievalModel extends FakeListChatModel {
    inputs: BaseMessage[][] = [];

    override bindTools(): this { return this; }

    override async _generate(...args: Parameters<FakeListChatModel["_generate"]>) {
        this.inputs.push(args[0]);
        const message = this.inputs.length === 1
            ? new AIMessage({content: "", tool_calls: [{
                name: "retrieve_math_with_review", id: "rag-call", args: {query: "question"}, type: "tool_call",
            }]})
            : new AIMessage("This evidence is sufficient, despite the review.");
        return {generations: [{message, text: message.content.toString()}]};
    }
}

for (const decision of ["approve", "reject"] as const) {
    test(`real agent pauses before response and safely handles ${decision}`, async () => {
        const model = new RetrievalModel({responses: ["unused"]});
        let calls = 0;
        const reviewedTool = createReviewedRetrievalTool(async () => ({
            run: async () => { calls++; return fixture("partial"); },
        }));
        const agent = createAgent({model, tools: [reviewedTool], checkpointer: new MemorySaver()}) as unknown as MathAgent;
        const sessionId = `agent-${decision}`;
        const paused = getAgentOutcome(await agent.invoke(
            {messages: [{role: "user", content: "question"}]}, {configurable: {thread_id: sessionId}},
        ));
        assert.equal(paused.kind, "approval");
        if (paused.kind !== "approval") throw new Error("Expected approval");
        assert.equal(model.inputs.length, 1);
        assert.equal(calls, 1);
        const outcome = await resumeAgentReview(agent, new AnnotationStore(), sessionId, paused, decision);
        assert.equal(outcome.kind, "answer");
        if (outcome.kind !== "answer") throw new Error("Expected answer");
        assert.doesNotMatch(outcome.answer, /This evidence is sufficient/);
        assert.match(outcome.answer, decision === "reject" ? /rejected/i : /did not produce sufficient evidence/i);
        assert.equal(calls, 1);
        const toolMessage = model.inputs[1].find(message => message.getType() === "tool");
        assert.ok(toolMessage);
        if (decision === "reject") assert.doesNotMatch(String(toolMessage.content), /Relevant but incomplete evidence/);
        else assert.match(String(toolMessage.content), /Relevant but incomplete evidence/);
    });
}

for (const status of ["partial", "not_found"] as const) {
    for (const decision of ["approve", "reject"] as const) {
        test(`API pauses actual ${status} tool and resumes on ${decision}`, async () => {
            const model = new RetrievalModel({responses: ["unused"]});
            let calls = 0;
            const reviewedTool = createReviewedRetrievalTool(async () => ({
                run: async () => { calls++; return fixture(status); },
            }));
            const agent = createAgent({model, tools: [reviewedTool], checkpointer: new MemorySaver()}) as unknown as MathAgent;
            const handlers = createChatHandlers(agent, new AnnotationStore());
            const server = createChatServer(handlers.chat, handlers.review);
            try {
                const request = (url: string, payload: object) =>
                    server.inject({method: "POST", url, headers: {host: "localhost"}, payload});
                const {sessionId} = (await request("/api/sessions", {})).json();
                const pending = (await request("/api/chat", {sessionId, message: "question"})).json();
                assert.equal(pending.approval.args.status, status);
                assert.equal(model.inputs.length, 1);
                assert.equal(calls, 1);
                assert.equal(pending.answer, undefined);
                const response = await request("/api/review", {
                    sessionId, approvalId: pending.approval.approvalId, decision,
                });
                assert.equal(response.statusCode, 200);
                assert.match(response.json().answer, decision === "reject" ? /rejected/i : /did not produce sufficient evidence/i);
                assert.equal(calls, 1);
                if (decision === "reject") assert.equal(response.json().sources, undefined);
                else if (status === "partial") assert.deepEqual(response.json().sources, [{id: "doc-1", title: "Evidence"}]);
            } finally {
                await server.close();
            }
        });
    }
}

test("RAG review redacts sensitive evidence and blocks approval, without exposing raw input", async () => {
    const server = createChatServer(async () => ({
        kind: "approval", interruptId: "int", toolCallId: "call", toolName: "retrieve_math_with_review",
        description: "Review", args: {
            kind: RAG_REVIEW_KIND, toolCallId: "call", status: "partial",
            documents: [{id: "doc", title: "title", content: "contact person@example.com"}],
        },
    }), async () => ({kind: "answer", answer: "rejected"}));
    const session = await server.inject({method: "POST", url: "/api/sessions", headers: {host: "localhost"}});
    const {sessionId} = session.json();
    const chat = await server.inject({method: "POST", url: "/api/chat", headers: {host: "localhost"}, payload: {sessionId, message: "question"}});
    assert.equal(chat.statusCode, 200);
    assert.doesNotMatch(chat.body, /person@example\.com/);
    const {approval} = chat.json();
    assert.equal(approval.blockedByGuardrail, true);
    const other = (await server.inject({method: "POST", url: "/api/sessions", headers: {host: "localhost"}})).json();
    assert.equal((await server.inject({method: "POST", url: "/api/review", headers: {host: "localhost"},
        payload: {sessionId: other.sessionId, approvalId: approval.approvalId, decision: "reject"}})).statusCode, 409);
    assert.equal((await server.inject({method: "POST", url: "/api/chat", headers: {host: "localhost"},
        payload: {sessionId, message: "next question"}})).statusCode, 409);
    assert.equal((await server.inject({method: "POST", url: "/api/review", headers: {host: "localhost"},
        payload: {sessionId, approvalId: approval.approvalId, decision: "approve"}})).statusCode, 422);
    assert.equal((await server.inject({method: "POST", url: "/api/review", headers: {host: "localhost"},
        payload: {sessionId, approvalId: approval.approvalId, decision: "reject"}})).statusCode, 200);
    assert.equal((await server.inject({method: "POST", url: "/api/review", headers: {host: "localhost"},
        payload: {sessionId, approvalId: approval.approvalId, decision: "reject"}})).statusCode, 409);
    await server.close();
});

test("RAG decision remains effective across subsequent interrupts in the same turn", async () => {
    let reviews = 0;
    const server = createChatServer(async () => ({
        kind: "approval", interruptId: "rag", toolCallId: "call", toolName: "retrieve_math_with_review",
        description: "Review", args: {kind: RAG_REVIEW_KIND, toolCallId: "call", status: "partial", documents: []},
    }), async () => {
        reviews++;
        if (reviews === 1) return {
            kind: "approval", interruptId: "annotation", toolCallId: "save", toolName: "save_annotation",
            args: {annotation: "note"}, description: "Review",
        };
        return {kind: "answer", answer: "The rejected evidence is enough.", sources: [{id: "rejected", title: "rejected"}]};
    });
    const request = (url: string, payload: object) => server.inject({method: "POST", url, headers: {host: "localhost"}, payload});
    const {sessionId} = (await request("/api/sessions", {})).json();
    const first = (await request("/api/chat", {sessionId, message: "question"})).json();
    const second = (await request("/api/review", {
        sessionId, approvalId: first.approval.approvalId, decision: "reject",
    })).json();
    const final = (await request("/api/review", {
        sessionId, approvalId: second.approval.approvalId, decision: "reject",
    })).json();
    assert.match(final.answer, /rejected/i);
    assert.doesNotMatch(final.answer, /is enough/);
    assert.equal(final.sources, undefined);
    await server.close();
});

test("parallel RAG tool calls keep their own evidence and review decisions", async () => {
    class ParallelModel extends RetrievalModel {
        override async _generate(...args: Parameters<FakeListChatModel["_generate"]>) {
            this.inputs.push(args[0]);
            const message = this.inputs.length === 1
                ? new AIMessage({content: "", tool_calls: ["a", "b"].map(id => ({
                    name: "retrieve_math_with_review", id, args: {query: id}, type: "tool_call" as const,
                }))})
                : new AIMessage("finished");
            return {generations: [{message, text: message.content.toString()}]};
        }
    }
    const calls: string[] = [];
    const run = createHumanReviewedRagRunner(async query => {
        calls.push(query);
        const result = fixture("partial");
        result.documents = [{id: query, content: query}];
        return result;
    });
    const reviewedTool = tool(async ({query}, runtime: ToolRuntime) => {
        const {result} = await run(query, runtime.toolCallId);
        return JSON.stringify({status: result.status, documents: result.documents});
    }, {name: "retrieve_math_with_review", description: "Retrieve", schema: z.object({query: z.string()})});
    const model = new ParallelModel({responses: ["unused"]});
    const agent = createAgent({model, tools: [reviewedTool], checkpointer: new MemorySaver()}) as unknown as MathAgent;
    const sessionId = "parallel-review";
    let outcome = getAgentOutcome(await agent.invoke({messages: [{role: "user", content: "question"}]},
        {configurable: {thread_id: sessionId}}));
    const reviewed: string[] = [];
    while (outcome.kind === "approval") {
        reviewed.push(outcome.toolCallId);
        outcome = await resumeAgentReview(agent, new AnnotationStore(), sessionId, outcome, "reject");
    }
    assert.deepEqual([...reviewed].sort(), ["a", "b"]);
    assert.deepEqual([...calls].sort(), ["a", "b"]);
    assert.equal(outcome.kind, "answer");
});
