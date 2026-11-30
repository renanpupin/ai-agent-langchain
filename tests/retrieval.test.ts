import assert from "node:assert/strict";
import {test} from "node:test";
import {AIMessage, type BaseMessage} from "@langchain/core/messages";
import {FakeListChatModel} from "@langchain/core/utils/testing";

import {createMathAgent} from "../src/agent/create-agent.js";
import {ask} from "../src/agent/conversation.js";
import {createMathRetriever} from "../src/agent/knowledge/retrieve.js";
import {retrieveMathDocumentsByKeyword} from "../src/agent/knowledge/retrieve-by-keyword.js";
import {retrieveMathKnowledgeTool} from "../src/agent/tools/retrieve-math-knowledge.js";
import {createRetrieveMathSemanticallyTool} from "../src/agent/tools/retrieve-math-semantically.js";
import {FakeMathEmbeddings} from "./fake-embeddings.js";

test("keyword retrieval uses exact indexed terms without embeddings", async () => {
    assert.deepEqual(
        retrieveMathDocumentsByKeyword("Explain the DISTRIBUTIVE property").map(document => document.id),
        ["distributive-property"],
    );
    assert.deepEqual(retrieveMathDocumentsByKeyword("How do I expand brackets?"), []);
    assert.equal(
        await retrieveMathKnowledgeTool.invoke({query: "prime number"}),
        "No matching math reference documents found.",
    );
    await assert.rejects(() => retrieveMathKnowledgeTool.invoke({query: " "}));
});

test("retrieval indexes once, matches vectors, and filters unrelated results", async () => {
    const embeddings = new FakeMathEmbeddings();
    const retrieve = createMathRetriever(embeddings);
    const matches = await retrieve("How do I expand brackets?");
    assert.deepEqual(matches.map(document => document.id), ["distributive-property"]);
    assert.match(matches[0].content, /a × \(b \+ c\)/);
    assert.deepEqual(await retrieve("What is a prime number?"), []);
    assert.equal(embeddings.documentCalls, 1);
    assert.equal(embeddings.queryCalls, 2);
    const tool = createRetrieveMathSemanticallyTool(embeddings);
    assert.equal(
        await tool.invoke({query: "prime number"}),
        "No matching math reference documents found.",
    );
    await assert.rejects(() => tool.invoke({query: " "}));
});

test("concurrent searches share the index and failed indexing can be retried", async () => {
    class UnreliableEmbeddings extends FakeMathEmbeddings {
        attempts = 0;

        override async embedDocuments(documents: string[]): Promise<number[][]> {
            this.attempts++;
            if (this.attempts === 1) throw new Error("Embedding service unavailable");
            return super.embedDocuments(documents);
        }
    }

    const embeddings = new UnreliableEmbeddings();
    const retrieve = createMathRetriever(embeddings);
    await assert.rejects(retrieve("expand brackets"), /Embedding service unavailable/);

    const [first, second] = await Promise.all([
        retrieve("expand brackets"),
        retrieve("swap factors"),
    ]);
    assert.equal(first[0].id, "distributive-property");
    assert.equal(second[0].id, "commutative-property");
    assert.equal(embeddings.attempts, 2);
    assert.equal(embeddings.documentCalls, 1);
});

class RetrievalModel extends FakeListChatModel {
    readonly inputs: BaseMessage[][] = [];
    toolName: "retrieve_math_knowledge" | "retrieve_math_semantically" = "retrieve_math_knowledge";

    override bindTools(): this {
        return this;
    }

    override async _generate(...args: Parameters<FakeListChatModel["_generate"]>) {
        this.inputs.push(args[0]);
        const message = this.inputs.length === 1
            ? new AIMessage({
                content: "",
                tool_calls: [{
                    name: this.toolName,
                    args: {query: "distributive property"},
                    id: "retrieval-call",
                    type: "tool_call",
                }],
            })
            : new AIMessage("The Distributive property explains multiplication over addition.");
        return {generations: [{message, text: message.content.toString()}]};
    }
}

for (const toolName of ["retrieve_math_knowledge", "retrieve_math_semantically"] as const) {
    test(`the agent passes ${toolName} results back to the model`, async () => {
        const model = new RetrievalModel({responses: ["unused"]});
        model.toolName = toolName;
        const embeddings = new FakeMathEmbeddings();
        const agent = createMathAgent(model, embeddings);

        const result = await ask(agent, "Explain the distributive property.", "rag-test");

        assert.equal(model.inputs.length, 2);
        const toolMessage = model.inputs[1].find(message => message.getType() === "tool");
        assert.ok(toolMessage);
        assert.match(String(toolMessage.content), /Distributive property/);
        assert.match(String(toolMessage.content), /a × \(b \+ c\)/);
        assert.match(String(result.messages.at(-1)?.content), /Distributive property/);
        assert.equal(embeddings.documentCalls, toolName === "retrieve_math_knowledge" ? 0 : 1);
        assert.equal(embeddings.queryCalls, toolName === "retrieve_math_knowledge" ? 0 : 1);
    });
}
