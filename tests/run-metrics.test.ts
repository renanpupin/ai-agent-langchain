import assert from "node:assert/strict";
import {test} from "node:test";
import {AIMessage} from "@langchain/core/messages";
import {FakeListChatModel} from "@langchain/core/utils/testing";
import {createMathAgent} from "../src/agent/create-agent.js";
import {AnnotationStore} from "../src/agent/annotations/store.js";
import {createRunMetrics} from "../src/reporting/run-metrics.js";
import {createChatHandlers} from "../src/server/chat-handlers.js";
import {FakeMathEmbeddings} from "./fake-embeddings.js";

class Model extends FakeListChatModel {
    calls = 0;
    override bindTools(): this { return this; }
    override async _generate() {
        this.calls++;
        const message = this.calls % 2 === 1
            ? new AIMessage({
                content: "", tool_calls: [{name: "multiply", args: {result: {a: 2, b: 3}}, id: `c${this.calls}`, type: "tool_call"}],
                usage_metadata: {input_tokens: 100, output_tokens: 20, total_tokens: 120},
            })
            : new AIMessage({content: "6", usage_metadata: {input_tokens: 150, output_tokens: 30, total_tokens: 180}});
        return {generations: [{message, text: message.text}]};
    }
}

test("usage aggregates current model calls and cost without checkpoint replay", async () => {
    const agent = createMathAgent(new Model({responses: ["unused"]}), new FakeMathEmbeddings());
    for (let turn = 0; turn < 2; turn++) {
        let now = 100;
        const metrics = createRunMetrics({input: 2, output: 4}, () => now);
        await agent.invoke({messages: [{role: "user", content: "calculate"}]}, {
            configurable: {thread_id: "metrics"}, callbacks: metrics.callbacks,
        });
        now = 135;
        assert.deepEqual(metrics.getMetrics(), {
            durationMs: 35, modelCalls: 2, measuredModelCalls: 2,
            inputTokens: 250, outputTokens: 50, estimatedCostUsd: 0.0007,
        });
    }
});

test("missing usage and missing prices are unavailable, not zero cost", async () => {
    const model = new FakeListChatModel({responses: ["answer"]});
    const metrics = createRunMetrics();
    await model.invoke("hello", {callbacks: metrics.callbacks});
    const result = metrics.getMetrics();
    assert.equal(result.modelCalls, 1);
    assert.equal(result.measuredModelCalls, 0);
    assert.equal(result.inputTokens, null);
    assert.equal(result.estimatedCostUsd, null);
});

test("partial usage and model failures do not appear as complete cost", async () => {
    class PartialModel extends FakeListChatModel {
        calls = 0;
        override bindTools(): this { return this; }
        override async _generate() {
            this.calls++;
            const message = this.calls === 1
                ? new AIMessage({content: "", tool_calls: [{name: "multiply", args: {result: {a: 2, b: 3}}, id: "partial", type: "tool_call"}], usage_metadata: {input_tokens: 10, output_tokens: 5, total_tokens: 15}})
                : new AIMessage("done");
            return {generations: [{message, text: message.text}]};
        }
    }
    const metrics = createRunMetrics({input: 2, output: 4});
    const agent = createMathAgent(new PartialModel({responses: ["unused"]}), new FakeMathEmbeddings());
    await agent.invoke({messages: [{role: "user", content: "calculate"}]}, {
        configurable: {thread_id: "partial-metrics"}, callbacks: metrics.callbacks,
    });
    const result = metrics.getMetrics();
    assert.equal(result.modelCalls, 2);
    assert.equal(result.measuredModelCalls, 1);
    assert.equal(result.inputTokens, 10);
    assert.equal(result.estimatedCostUsd, null);
});

test("web chat and review outcomes include distinct execution metrics", async () => {
    class ApprovalModel extends FakeListChatModel {
        calls = 0;
        override bindTools(): this { return this; }
        override async _generate() {
            this.calls++;
            const usage_metadata = {input_tokens: 10, output_tokens: 5, total_tokens: 15};
            const message = this.calls === 1
                ? new AIMessage({content: "", tool_calls: [{name: "save_annotation", args: {annotation: "safe note"}, id: "save", type: "tool_call"}], usage_metadata})
                : new AIMessage({content: "done", usage_metadata});
            return {generations: [{message, text: message.text}]};
        }
    }
    const annotations = new AnnotationStore();
    const agent = createMathAgent(new ApprovalModel({responses: ["unused"]}), new FakeMathEmbeddings(), undefined, annotations);
    const handlers = createChatHandlers(agent, annotations);
    const first = await handlers.chat("save", "metrics-review");
    assert.equal(first.kind, "approval");
    assert.equal(first.metrics.modelCalls, 1);
    assert.equal(first.metrics.inputTokens, 10);
    assert.equal(first.metrics.estimatedCostUsd, null);
    if (first.kind !== "approval") throw new Error("Expected approval");
    const review = await handlers.review("metrics-review", first, "approve");
    assert.equal(review.kind, "answer");
    assert.equal(review.metrics.modelCalls, 1);
    assert.equal(review.metrics.inputTokens, 10);
});
