import assert from "node:assert/strict";
import {test} from "node:test";
import {AIMessage, type BaseMessage} from "@langchain/core/messages";
import {FakeListChatModel} from "@langchain/core/utils/testing";

import {createMathAgent} from "../src/agent/create-agent.js";
import {ask} from "../src/agent/conversation.js";
import {createAgenticMathRetriever, MAX_RETRIEVAL_ATTEMPTS} from "../src/agent/knowledge/agentic-retrieve.js";
import {MATH_DOCUMENTS} from "../src/agent/knowledge/math-documents.js";
import {retrieveMathAgenticallyTool} from "../src/agent/tools/retrieve-math-agentically.js";
import {createRetrievalSources} from "../src/server/retrieval-sources.js";
import {FakeMathEmbeddings} from "./fake-embeddings.js";

const documents = MATH_DOCUMENTS.map(({id, title, content}) => ({id, title, content}));
const [distributive, commutative] = documents;

test("sufficient initial results stop immediately and exclude unrelated documents", async () => {
    const calls: string[] = [];
    const retrieve = createAgenticMathRetriever(query => {
        calls.push(query);
        return [distributive, commutative];
    });
    assert.deepEqual(await retrieve("distributive property"), [distributive]);
    assert.deepEqual(calls, ["distributive property"]);
});

test("reformulates once and combines distinct retrieved documents for requested concepts", async () => {
    const calls: string[] = [];
    const retrieve = createAgenticMathRetriever(query => {
        calls.push(query);
        return calls.length === 1 ? [distributive] : [distributive, commutative];
    });
    assert.deepEqual(await retrieve("expand brackets and swap factors"), [distributive, commutative]);
    assert.deepEqual(calls, ["expand brackets and swap factors", "distributive commutative"]);
});

test("missing requested coverage is not returned as a complete answer and attempts are bounded", async () => {
    const calls: string[] = [];
    const retrieve = createAgenticMathRetriever(query => {
        calls.push(query);
        return [distributive];
    });
    assert.deepEqual(await retrieve("expand brackets and swap factors"), []);
    assert.equal(calls.length, MAX_RETRIEVAL_ATTEMPTS);
    assert.deepEqual(await createAgenticMathRetriever(() => [commutative])("distributive property"), []);
});

test("unknown queries use retrieval results, rewrite at most once and propagate errors", async () => {
    const calls: string[] = [];
    const retrieve = createAgenticMathRetriever(query => {
        calls.push(query);
        return [];
    });
    assert.deepEqual(await retrieve("What is a prime number?"), []);
    assert.deepEqual(calls, ["What is a prime number?", "prime number"]);
    assert.deepEqual(await createAgenticMathRetriever(() => [distributive])("a new paraphrase"), [distributive]);
    await assert.rejects(createAgenticMathRetriever(() => { throw new Error("backend failed"); })("expand brackets"), /backend failed/);
});

test("agentic tool retries with a canonical query", async () => {
    const result = JSON.parse(await retrieveMathAgenticallyTool.invoke({query: "expanding brackets"}));
    assert.equal(result[0].id, distributive.id);
});

test("agentic tool collects sources for all requested properties", async () => {
    const sources = createRetrievalSources();
    const result = await retrieveMathAgenticallyTool.invoke(
        {query: "distributive and associative and swap factors"},
        {callbacks: sources.callbacks},
    );
    assert.equal(JSON.parse(result).length, 3);
    assert.equal(sources.getSources().length, 3);
});

test("agent automatically uses bounded fallback and reports only real retrieved sources", async () => {
    class Model extends FakeListChatModel {
        readonly inputs: BaseMessage[][] = [];
        override bindTools(): this { return this; }
        override async _generate(...args: Parameters<FakeListChatModel["_generate"]>) {
            this.inputs.push(args[0]);
            const message = this.inputs.length === 1
                ? new AIMessage({content: "", tool_calls: [{
                    name: "retrieve_math_agentically",
                    args: {query: "expand brackets"},
                    id: "fallback",
                    type: "tool_call",
                }]})
                : new AIMessage("The Distributive property explains expansion.");
            return {generations: [{message, text: message.content.toString()}]};
        }
    }

    const model = new Model({responses: ["unused"]});
    const sources = createRetrievalSources();
    const result = await ask(createMathAgent(model, new FakeMathEmbeddings()), "Explain expansion.", "agentic-rag", sources.callbacks);
    const toolMessage = model.inputs[1].find(message => message.getType() === "tool");
    assert.ok(toolMessage);
    assert.deepEqual(JSON.parse(String(toolMessage.content)), [distributive]);
    assert.deepEqual(sources.getSources(), [{id: distributive.id, title: distributive.title}]);
    assert.equal(model.inputs.length, 2);
    assert.match(String(result.messages.at(-1)?.content), /Distributive property/);
});
