import assert from "node:assert/strict";
import {test} from "node:test";
import {AIMessage, HumanMessage, SystemMessage, ToolMessage, type BaseMessage} from "@langchain/core/messages";
import {FakeListChatModel} from "@langchain/core/utils/testing";
import {isToolApprovalInterrupt} from "langchain";
import {createMathAgent} from "../src/agent/create-agent.js";
import {MAX_CONTEXT_TURNS, selectRecentTurns} from "../src/agent/context-window.js";
import {ask} from "../src/agent/conversation.js";
import {AnnotationStore} from "../src/agent/annotations/store.js";
import {resumeAgentReview} from "../src/server/agent-review.js";
import {FakeMathEmbeddings} from "./fake-embeddings.js";

test("window preserves system messages and complete recent tool exchanges", () => {
    const system = new SystemMessage("system");
    const messages: BaseMessage[] = [
        system, new HumanMessage("old"), new AIMessage("old answer"),
        new HumanMessage("recent"), new AIMessage({content: "", tool_calls: [
            {name: "multiply", args: {result: {a: 2, b: 3}}, id: "call", type: "tool_call"},
        ]}), new ToolMessage({content: "6", tool_call_id: "call"}), new AIMessage("6"),
        new HumanMessage("current"),
    ];
    assert.deepEqual(selectRecentTurns(messages, 2), [system, ...messages.slice(3)]);
    assert.deepEqual(selectRecentTurns(messages, 3), messages);
    assert.throws(() => selectRecentTurns(messages, 0), /positive integer/);
});

test("only recent turns are sent to the model while checkpoint history stays intact", async () => {
    class Model extends FakeListChatModel {
        inputs: BaseMessage[][] = [];
        override bindTools(): this { return this; }
        override async _generate(...args: Parameters<FakeListChatModel["_generate"]>) {
            this.inputs.push(args[0]);
            return super._generate(...args);
        }
    }
    const model = new Model({responses: ["answer"]});
    const agent = createMathAgent(model, new FakeMathEmbeddings());
    let result;
    for (let i = 0; i <= MAX_CONTEXT_TURNS; i++) result = await ask(agent, `question ${i}`, "context");
    assert.ok(result);
    assert.equal(result.messages.length, 2 * (MAX_CONTEXT_TURNS + 1));
    const visible = model.inputs.at(-1)!.filter(message => !isSystem(message)).map(message => message.content);
    assert.equal(visible.length, MAX_CONTEXT_TURNS * 2 - 1);
    assert.equal(visible[0], "question 1");
    assert.equal(visible.at(-1), `question ${MAX_CONTEXT_TURNS}`);
});

function isSystem(message: BaseMessage) {
    return message.getType() === "system";
}

test("review after a long conversation preserves the current tool exchange", async () => {
    class Model extends FakeListChatModel {
        calls = 0;
        inputs: BaseMessage[][] = [];
        override bindTools(): this { return this; }
        override async _generate(...args: Parameters<FakeListChatModel["_generate"]>) {
            this.inputs.push(args[0]);
            this.calls++;
            const message = this.calls === MAX_CONTEXT_TURNS + 1
                ? new AIMessage({content: "", tool_calls: [{
                    name: "save_annotation", args: {annotation: "safe note"}, id: "save-call", type: "tool_call",
                }]})
                : new AIMessage("done");
            return {generations: [{message, text: message.text}]};
        }
    }
    const model = new Model({responses: ["unused"]});
    const store = new AnnotationStore();
    const agent = createMathAgent(model, new FakeMathEmbeddings(), undefined, store);
    for (let i = 0; i < MAX_CONTEXT_TURNS; i++) await ask(agent, `question ${i}`, "context-review");
    const pending = await ask(agent, "save note", "context-review");
    const interrupt = pending.__interrupt__?.find(isToolApprovalInterrupt);
    assert.ok(interrupt?.id);
    const result = await resumeAgentReview(agent, store, "context-review", {
        interruptId: interrupt.id,
        toolCallId: interrupt.value.tool_call_id,
        toolName: interrupt.value.name,
        args: interrupt.value.args,
        description: interrupt.value.description,
    }, "approve");
    assert.equal(result.kind, "answer");
    assert.equal(store.list("context-review").length, 1);
    const last = model.inputs.at(-1)!;
    assert.ok(last.some(message => message.getType() === "tool" && message.content.toString().includes("safe note")));
    assert.ok(last.some(message => message.getType() === "human" && message.content === "save note"));
    assert.ok(!last.some(message => message.getType() === "human" && message.content === "question 0"));
});
