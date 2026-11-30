import assert from "node:assert/strict";
import {execFileSync} from "node:child_process";
import {mkdtemp, rm} from "node:fs/promises";
import {tmpdir} from "node:os";
import {join} from "node:path";
import {test} from "node:test";
import {AIMessage, type BaseMessage} from "@langchain/core/messages";
import {FakeListChatModel} from "@langchain/core/utils/testing";

import {ask} from "../src/agent/conversation.js";
import {createMathAgent} from "../src/agent/create-agent.js";
import {createLanceMathRetriever} from "../src/agent/knowledge/retrieve-from-lancedb.js";
import {createRetrieveMathFromLanceDBTool} from "../src/agent/tools/retrieve-math-from-lancedb.js";
import {FakeMathEmbeddings} from "./fake-embeddings.js";

test("custom embeddings require an explicit identity for persistent indexing", async () => {
    const tool = createRetrieveMathFromLanceDBTool(new FakeMathEmbeddings(), "unused", undefined);
    await assert.rejects(() => tool.invoke({query: "expand brackets"}), /embedding model ID is required/);
    assert.throws(() => createLanceMathRetriever(new FakeMathEmbeddings(), "unused", " "), /embedding model ID is required/);
});

test("LanceDB persists the index, reuses it and filters by cosine similarity", async t => {
    const path = await mkdtemp(join(tmpdir(), "math-lancedb-"));
    t.after(() => rm(path, {recursive: true, force: true}));
    const embeddings = new FakeMathEmbeddings();
    const retrieve = createLanceMathRetriever(embeddings, path, "fake-v1");
    const [first, second] = await Promise.all([retrieve("expand brackets"), retrieve("swap factors")]);
    assert.equal(first[0].id, "distributive-property");
    assert.equal(second[0].id, "commutative-property");
    assert.deepEqual(await retrieve("prime number"), []);
    assert.equal(embeddings.documentCalls, 1);

    const reopenedEmbeddings = new FakeMathEmbeddings();
    const reopened = createLanceMathRetriever(reopenedEmbeddings, path, "fake-v1");
    assert.equal((await reopened("regroup factors"))[0].id, "associative-property");
    assert.equal(reopenedEmbeddings.documentCalls, 0);

    const childScript = `
        import {createLanceMathRetriever} from "./src/agent/knowledge/retrieve-from-lancedb.ts";
        import {FakeMathEmbeddings} from "./tests/fake-embeddings.ts";
        const embeddings = new FakeMathEmbeddings();
        const results = await createLanceMathRetriever(embeddings, process.argv[1], "fake-v1")("expand brackets");
        console.log(JSON.stringify({id: results[0]?.id, documentCalls: embeddings.documentCalls}));
    `;
    const output = execFileSync(process.execPath, ["--import", "tsx", "--input-type=module", "-e", childScript, path], {encoding: "utf8"});
    assert.deepEqual(JSON.parse(output), {id: "distributive-property", documentCalls: 0});

    const changedModel = new FakeMathEmbeddings();
    await createLanceMathRetriever(changedModel, path, "fake-v2")("expand brackets");
    assert.equal(changedModel.documentCalls, 1);
});

test("agent uses LanceDB tool and passes its documents to the model", async t => {
    const path = await mkdtemp(join(tmpdir(), "math-lancedb-agent-"));
    t.after(() => rm(path, {recursive: true, force: true}));

    class LanceModel extends FakeListChatModel {
        readonly inputs: BaseMessage[][] = [];
        override bindTools(): this { return this; }
        override async _generate(...args: Parameters<FakeListChatModel["_generate"]>) {
            this.inputs.push(args[0]);
            const message = this.inputs.length === 1
                ? new AIMessage({content: "", tool_calls: [{
                    name: "retrieve_math_from_lancedb",
                    args: {query: "expand brackets"},
                    id: "lancedb-call",
                    type: "tool_call",
                }]})
                : new AIMessage("The Distributive property explains multiplication over addition.");
            return {generations: [{message, text: message.content.toString()}]};
        }
    }

    const model = new LanceModel({responses: ["unused"]});
    const agent = createMathAgent(model, new FakeMathEmbeddings(), {path, embeddingModelId: "fake-v1"});
    const result = await ask(agent, "Use LanceDB to explain expansion.", "lance-test");
    const toolMessage = model.inputs[1].find(message => message.getType() === "tool");
    assert.ok(toolMessage);
    assert.match(String(toolMessage.content), /Distributive property/);
    assert.match(String(result.messages.at(-1)?.content), /Distributive property/);
});
