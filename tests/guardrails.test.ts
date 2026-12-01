import assert from "node:assert/strict";
import {test} from "node:test";
import {AIMessage} from "@langchain/core/messages";
import {FakeListChatModel} from "@langchain/core/utils/testing";
import {MemorySaver} from "@langchain/langgraph";
import {createAgent} from "langchain";

import {createGuardrails, MAX_MODEL_CALLS_PER_RUN, MAX_MULTIPLICAND, MAX_TOOL_CALLS_PER_RUN} from "../src/agent/guardrails.js";
import {createMathAgent} from "../src/agent/create-agent.js";
import {multiplyTool} from "../src/agent/tools/multiply.js";
import {FakeMathEmbeddings} from "./fake-embeddings.js";

test("multiply validates finite values and magnitude at the tool boundary", async () => {
    assert.equal(await multiplyTool.invoke({result: {a: 8, b: 6}}), 48);
    assert.equal(await multiplyTool.invoke({result: {a: -MAX_MULTIPLICAND, b: MAX_MULTIPLICAND}}), -1_000_000_000_000);
    for (const value of [Infinity, -Infinity, NaN, MAX_MULTIPLICAND + 1, -MAX_MULTIPLICAND - 1]) {
        await assert.rejects(() => multiplyTool.invoke({result: {a: value, b: 1}}));
    }
});

class LoopModel extends FakeListChatModel {
    calls = 0;
    batchSize: number;
    constructor(batchSize: number) {
        super({responses: ["unused"]});
        this.batchSize = batchSize;
    }
    override bindTools(): this { return this; }
    override async _generate() {
        this.calls++;
        const message = new AIMessage({
            content: "",
            tool_calls: Array.from({length: this.batchSize}, (_, index) => ({
                name: "multiply",
                args: {result: {a: 2, b: 3}},
                id: `${this.calls}-${index}`,
                type: "tool_call" as const,
            })),
        });
        return {generations: [{message, text: ""}]};
    }
}

test("tool call limit blocks an oversized parallel batch before execution", async () => {
    const model = new LoopModel(MAX_TOOL_CALLS_PER_RUN + 1);
    const agent = createMathAgent(model, new FakeMathEmbeddings());
    await assert.rejects(
        () => agent.invoke(
            {messages: [{role: "user", content: "calculate"}]},
            {configurable: {thread_id: "tool-limit"}},
        ),
        /tool call limit/i,
    );
    assert.equal(model.calls, 1);
});

test("the allowed tool-call boundary succeeds and resets for the next turn", async () => {
    class BoundaryModel extends LoopModel {
        override async _generate() {
            if (this.calls % 2 === 0) return super._generate();
            this.calls++;
            return {generations: [{message: new AIMessage("done"), text: "done"}]};
        }
    }

    const model = new BoundaryModel(MAX_TOOL_CALLS_PER_RUN);
    const agent = createAgent({
        model,
        tools: [multiplyTool],
        middleware: [...createGuardrails()],
        checkpointer: new MemorySaver(),
    });
    const config = {configurable: {thread_id: "limit-reset"}};
    for (let turn = 0; turn < 2; turn++) {
        const result = await agent.invoke({messages: [{role: "user", content: "calculate"}]}, config);
        assert.equal(result.messages.at(-1)?.content, "done");
    }
    assert.equal(model.calls, 4);
});

test("model call limit stops repeated requests independently of tool limit", async () => {
    const model = new LoopModel(1);
    const agent = createAgent({model, tools: [multiplyTool], middleware: [createGuardrails()[0]]});
    await assert.rejects(
        () => agent.invoke({messages: [{role: "user", content: "calculate"}]}),
        /model call limits exceeded/i,
    );
    assert.equal(model.calls, MAX_MODEL_CALLS_PER_RUN);
});
