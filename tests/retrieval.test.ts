import assert from "node:assert/strict";
import {test} from "node:test";
import {AIMessage, type BaseMessage} from "@langchain/core/messages";
import {FakeListChatModel} from "@langchain/core/utils/testing";

import {createMathAgent} from "../src/agent/create-agent.js";
import {ask} from "../src/agent/conversation.js";
import {retrieveMathDocuments} from "../src/agent/knowledge/retrieve.js";
import {retrieveMathKnowledgeTool} from "../src/agent/tools/retrieve-math-knowledge.js";

test("retrieval selects matching references and handles unknown concepts", async () => {
    const matches = retrieveMathDocuments("Explain the DISTRIBUTIVE property of multiplication");
    assert.deepEqual(matches.map(document => document.id), ["distributive-property"]);
    assert.match(matches[0].content, /a × \(b \+ c\)/);
    assert.deepEqual(retrieveMathDocuments("What is a prime number?"), []);
    assert.equal(
        await retrieveMathKnowledgeTool.invoke({query: "prime number"}),
        "No matching math reference documents found.",
    );
    await assert.rejects(() => retrieveMathKnowledgeTool.invoke({query: " "}));
});

class RetrievalModel extends FakeListChatModel {
    readonly inputs: BaseMessage[][] = [];

    override bindTools(): this {
        return this;
    }

    override async _generate(...args: Parameters<FakeListChatModel["_generate"]>) {
        this.inputs.push(args[0]);
        const message = this.inputs.length === 1
            ? new AIMessage({
                content: "",
                tool_calls: [{
                    name: "retrieve_math_knowledge",
                    args: {query: "distributive property"},
                    id: "retrieval-call",
                    type: "tool_call",
                }],
            })
            : new AIMessage("The Distributive property explains multiplication over addition.");
        return {generations: [{message, text: message.content.toString()}]};
    }
}

test("the agent passes retrieved reference content back to the model", async () => {
    const model = new RetrievalModel({responses: ["unused"]});
    const agent = createMathAgent(model);

    const result = await ask(agent, "Explain the distributive property.", "rag-test");

    assert.equal(model.inputs.length, 2);
    const toolMessage = model.inputs[1].find(message => message.getType() === "tool");
    assert.ok(toolMessage);
    assert.match(String(toolMessage.content), /Distributive property/);
    assert.match(String(toolMessage.content), /a × \(b \+ c\)/);
    assert.match(String(result.messages.at(-1)?.content), /Distributive property/);
});
