import assert from "node:assert/strict";
import {test} from "node:test";
import type {BaseMessage} from "@langchain/core/messages";
import {FakeListChatModel} from "@langchain/core/utils/testing";

import {createMathAgent} from "../src/agent/create-agent.js";
import {ask} from "../src/agent/conversation.js";
import {FakeMathEmbeddings} from "./fake-embeddings.js";

class RecordingModel extends FakeListChatModel {
    readonly inputs: BaseMessage[][] = [];

    override bindTools(): this {
        return this;
    }

    override async _generate(...args: Parameters<FakeListChatModel["_generate"]>) {
        this.inputs.push(args[0]);
        return super._generate(...args);
    }
}

test("conversation history is shared within a thread and isolated across threads", async () => {
    const model = new RecordingModel({
        responses: ["48"],
    });
    const agent = createMathAgent(model, new FakeMathEmbeddings());

    const first = await ask(agent, "What is 8 multiplied by 6?", "thread-a");
    const second = await ask(agent, "Multiply that result by 2.", "thread-a");
    const other = await ask(agent, "Hello", "thread-b");

    assert.deepEqual(first.messages.map(message => message.content), [
        "What is 8 multiplied by 6?",
        "48",
    ]);
    assert.deepEqual(second.messages.map(message => message.content), [
        "What is 8 multiplied by 6?",
        "48",
        "Multiply that result by 2.",
        "48",
    ]);
    assert.deepEqual(other.messages.map(message => message.content), ["Hello", "48"]);
    assert.deepEqual(
        model.inputs[1].filter(message => message.getType() !== "system").map(message => message.content),
        ["What is 8 multiplied by 6?", "48", "Multiply that result by 2."],
    );
    assert.deepEqual(
        model.inputs[2].filter(message => message.getType() !== "system").map(message => message.content),
        ["Hello"],
    );
});
