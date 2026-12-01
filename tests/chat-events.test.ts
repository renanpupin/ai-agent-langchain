import assert from "node:assert/strict";
import {test} from "node:test";
import {AIMessage} from "@langchain/core/messages";
import {FakeListChatModel} from "@langchain/core/utils/testing";

import {createMathAgent} from "../src/agent/create-agent.js";
import {AnnotationStore} from "../src/agent/annotations/store.js";
import {MAX_TOOL_CALLS_PER_RUN} from "../src/agent/guardrails.js";
import {createChatEvents, type ChatEvent} from "../src/reporting/chat-events.js";
import {getAgentOutcome, resumeAgentReview} from "../src/server/agent-review.js";
import {FakeMathEmbeddings} from "./fake-embeddings.js";

class ToolModel extends FakeListChatModel {
    calls = 0;
    constructor(private readonly argument: number | null) {
        super({responses: ["unused"]});
    }
    override bindTools(): this { return this; }
    override async _generate() {
        this.calls++;
        const message = this.calls === 1 && this.argument !== null
            ? new AIMessage({content: "", tool_calls: [{
                name: "multiply",
                args: {result: {a: this.argument, b: 2}},
                id: "call-1",
                type: "tool_call",
            }]})
            : new AIMessage("private response");
        return {generations: [{message, text: ""}]};
    }
}

    test("parallel executions have separate event IDs and no conversation content", async () => {
        const events: ChatEvent[] = [];
        await Promise.all([8, 9].map(async value => {
            const logger = createChatEvents(event => events.push(event));
            const agent = createMathAgent(new ToolModel(value), new FakeMathEmbeddings());
            logger.start("chat");
            await agent.invoke(
                {messages: [{role: "user", content: "private prompt"}]},
                {configurable: {thread_id: `private-thread-${value}`}, callbacks: logger.callbacks},
            );
            logger.finish("answer");
        }));
        const ids = new Set(events.map(event => event.executionId));
        assert.equal(ids.size, 2);
        for (const id of ids) {
            assert.equal(events.filter(event => event.executionId === id && event.event === "tool.completed").length, 1);
        }
        assert.doesNotMatch(JSON.stringify(events), /private/);
    });

    test("tool limit is recorded even when the proposed calls never execute", async () => {
        class BatchModel extends FakeListChatModel {
            override bindTools(): this { return this; }
            override async _generate() {
                const message = new AIMessage({content: "", tool_calls: Array.from(
                    {length: MAX_TOOL_CALLS_PER_RUN + 1},
                    (_, index) => ({name: "multiply", args: {result: {a: 2, b: 3}}, id: `${index}`, type: "tool_call" as const}),
                )});
                return {generations: [{message, text: ""}]};
            }
        }
        const events: ChatEvent[] = [];
        const logger = createChatEvents(event => events.push(event));
        const agent = createMathAgent(new BatchModel({responses: ["unused"]}), new FakeMathEmbeddings());
        logger.start("chat");
        await assert.rejects(async () => {
            try {
                await agent.invoke({messages: [{role: "user", content: "calculate"}]}, {
                    configurable: {thread_id: "events-limit"}, callbacks: logger.callbacks,
                });
            } catch (error) {
                logger.fail(error);
                throw error;
            }
        }, /tool call limit/i);
        assert.equal(events.filter(event => event.event === "tool.requested").length, MAX_TOOL_CALLS_PER_RUN + 1);
        assert.equal(events.filter(event => event.event === "tool.started").length, 0);
        assert.equal(events.filter(event => event.event === "run.limit_reached").length, 1);
    });

    for (const decision of ["approve", "reject"] as const) {
        test(`review ${decision} observes the resumed execution without replaying the proposal`, async () => {
            class AnnotationModel extends FakeListChatModel {
                calls = 0;
                override bindTools(): this { return this; }
                override async _generate() {
                    const message = ++this.calls === 1
                        ? new AIMessage({content: "", tool_calls: [{
                            name: "save_annotation", args: {annotation: "private annotation"},
                            id: "annotation-call", type: "tool_call",
                        }]})
                        : new AIMessage("done");
                    return {generations: [{message, text: ""}]};
                }
            }
            const events: ChatEvent[] = [];
            const store = new AnnotationStore();
            const agent = createMathAgent(new AnnotationModel({responses: ["unused"]}), new FakeMathEmbeddings(), undefined, store);
            const first = createChatEvents(event => events.push(event));
            first.start("chat");
            const initial = getAgentOutcome(await agent.invoke(
                {messages: [{role: "user", content: "private request"}]},
                {configurable: {thread_id: `review-${decision}`}, callbacks: first.callbacks},
            ));
            assert.equal(initial.kind, "approval");
            if (initial.kind !== "approval") throw new Error("Expected approval");
            first.finish(initial.kind);
            const second = createChatEvents(event => events.push(event));
            second.start("review", decision);
            const resumed = await resumeAgentReview(agent, store, `review-${decision}`, initial, decision, second.callbacks);
            second.finish(resumed.kind);
            assert.equal(events.filter(event => event.event === "tool.requested").length, 1);
            assert.equal(events.filter(event => event.event === "tool.started").length, decision === "approve" ? 1 : 0);
            assert.equal(events.filter(event => event.event === "tool.completed").length, decision === "approve" ? 1 : 0);
            assert.equal(new Set(events.map(event => event.executionId)).size, 2);
            assert.doesNotMatch(JSON.stringify(events), /private|annotation-call/);
        });
    }
for (const argument of [null, 8, 1_000_000_001]) {
    test(`chat events report tool activity for ${argument}`, async () => {
        const events: ChatEvent[] = [];
        const logger = createChatEvents(event => events.push(event));
        const agent = createMathAgent(new ToolModel(argument), new FakeMathEmbeddings());
        logger.start("chat");
        const result = await agent.invoke(
            {messages: [{role: "user", content: "private prompt"}]},
            {configurable: {thread_id: `events-${argument}`}, callbacks: logger.callbacks},
        );
        logger.finish("answer");
        assert.equal(events.filter(event => event.event === "tool.requested").length, argument === null ? 0 : 1);
        assert.equal(events.filter(event => event.event === "tool.started").length, argument === 8 ? 1 : 0);
        assert.equal(events.filter(event => event.event === "tool.completed").length, argument === 8 ? 1 : 0);
        assert.ok(events.filter(event => event.event.startsWith("tool.")).every(event => event.tool === "multiply"));
        if (argument === 1_000_000_001) {
            assert.ok(result.messages.some(message => message.getType() === "tool" && "status" in message && message.status === "error"));
            assert.equal(events.filter(event => event.event === "tool.validation_rejected").length, 1);
        }
        assert.equal(new Set(events.map(event => event.executionId)).size, 1);
        assert.doesNotMatch(JSON.stringify(events), /private|1000000001|call-1/);
    });
}

test("a tool execution failure is reported once without logging the error", async () => {
    class FailingEmbeddings extends FakeMathEmbeddings {
        override async embedDocuments(_documents: string[]): Promise<number[][]> {
            throw new Error("private embedding error");
        }
    }
    class RetrievalModel extends FakeListChatModel {
        calls = 0;
        override bindTools(): this { return this; }
        override async _generate() {
            const message = ++this.calls === 1
                ? new AIMessage({content: "", tool_calls: [{
                    name: "retrieve_math_semantically",
                    args: {query: "private query"},
                    id: "retrieval-call",
                    type: "tool_call",
                }]})
                : new AIMessage("done");
            return {generations: [{message, text: ""}]};
        }
    }
    const events: ChatEvent[] = [];
    const logger = createChatEvents(event => events.push(event));
    const agent = createMathAgent(new RetrievalModel({responses: ["unused"]}), new FailingEmbeddings());
    await assert.rejects(() => agent.invoke(
        {messages: [{role: "user", content: "private prompt"}]},
        {configurable: {thread_id: "retrieval-failure"}, callbacks: logger.callbacks},
    ), /private embedding error/);
    assert.equal(events.filter(event => event.event === "tool.started").length, 1);
    assert.equal(events.filter(event => event.event === "tool.failed").length, 1);
    assert.doesNotMatch(JSON.stringify(events), /private|retrieval-call/);
});

test("structured evaluator tool calls are not counted as agent tool requests", () => {
    const events: ChatEvent[] = [];
    const logger = createChatEvents(event => events.push(event));
    const output = {generations: [[{text: "", message: new AIMessage({
        content: "", tool_calls: [{name: "evaluation_schema", args: {}, id: "schema", type: "tool_call"}],
    })}]]};
    logger.callbacks[0].handleLLMEnd(output, "evaluation", undefined, ["purpose:rag-evaluation"]);
    assert.equal(events.length, 0);
    logger.callbacks[0].handleLLMEnd(output, "agent");
    assert.equal(events.filter(event => event.event === "tool.requested").length, 1);
});
