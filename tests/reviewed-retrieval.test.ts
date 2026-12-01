import assert from "node:assert/strict";
import {test} from "node:test";
import {AIMessage} from "@langchain/core/messages";
import {FakeListChatModel} from "@langchain/core/utils/testing";
import {createAgent} from "langchain";

import {createRagWorkflow} from "../src/agent/rag/workflow.js";
import {evaluationConfig} from "../src/agent/rag/config.js";
import {createReviewedRetrievalTool} from "../src/agent/tools/retrieve-math-with-review.js";
import {createChatEvents, type ChatEvent} from "../src/reporting/chat-events.js";
import {createRunMetrics} from "../src/reporting/run-metrics.js";
import {createRetrievalSources} from "../src/server/retrieval-sources.js";

test("nested evaluator calls are measured but do not appear as agent tool requests", async () => {
    class AgentModel extends FakeListChatModel {
        calls = 0;
        override bindTools(): this { return this; }
        override async _generate() {
            const message = ++this.calls === 1
                ? new AIMessage({content: "", tool_calls: [{
                    name: "retrieve_math_with_review", args: {query: "distributive"},
                    id: "search", type: "tool_call",
                }], usage_metadata: {input_tokens: 10, output_tokens: 5, total_tokens: 15}})
                : new AIMessage({content: "done", usage_metadata: {input_tokens: 10, output_tokens: 5, total_tokens: 15}});
            return {generations: [{message, text: message.text}]};
        }
    }
    class EvaluatorModel extends FakeListChatModel {
        override async _generate() {
            const message = new AIMessage({content: "", tool_calls: [{
                name: "schema_response", args: {}, id: "schema", type: "tool_call",
            }], usage_metadata: {input_tokens: 20, output_tokens: 10, total_tokens: 30}});
            return {generations: [{message, text: ""}]};
        }
    }
    const evaluator = new EvaluatorModel({responses: ["unused"]});
    const workflow = createRagWorkflow({
        search: () => [{id: "d", title: "Reference", content: "document"}],
        evaluate: async (_input, config) => {
            await evaluator.invoke("private prompt", evaluationConfig(config));
            return {assessments: [{id: "d", relevant: true}], sufficient: true};
        },
        reformulate: () => { throw new Error("unexpected reformulation"); },
    });
    const retrieval = createReviewedRetrievalTool(async () => workflow);
    const events: ChatEvent[] = [];
    const logger = createChatEvents(event => events.push(event));
    const metrics = createRunMetrics({input: 2, output: 4});
    const sources = createRetrievalSources();
    const agent = createAgent({model: new AgentModel({responses: ["unused"]}), tools: [retrieval]});
    const result = await agent.invoke({messages: [{role: "user", content: "private question"}]}, {
        callbacks: [...logger.callbacks, ...metrics.callbacks, ...sources.callbacks],
    });
    assert.equal(result.messages.at(-1)?.text, "done");
    assert.deepEqual(sources.getSources(), [{id: "d", title: "Reference"}]);
    assert.equal(events.filter(event => event.event === "tool.requested").length, 1);
    assert.equal(events.filter(event => event.event === "tool.started").length, 1);
    assert.equal(events.filter(event => event.event === "tool.completed").length, 1);
    assert.equal(metrics.getMetrics().modelCalls, 3);
    assert.equal(metrics.getMetrics().inputTokens, 40);
    assert.equal(metrics.getMetrics().outputTokens, 20);
    assert.doesNotMatch(JSON.stringify(events), /private|schema/);
});

test("tool exposes insufficient results as partial, without inventing sources", async () => {
    const workflow = createRagWorkflow({
        search: () => [{id: "d", title: "Reference", content: "document"}],
        evaluate: () => ({assessments: [{id: "d", relevant: true}], sufficient: false}),
        reformulate: () => "same",
    }, {maxSearches: 1});
    const sources = createRetrievalSources();
    const tool = createReviewedRetrievalTool(async () => workflow);
    const result = JSON.parse(await tool.invoke({query: "question"}, {callbacks: sources.callbacks}));
    assert.equal(result.status, "partial");
    assert.equal(result.searches, 1);
    assert.deepEqual(sources.getSources(), [{id: "d", title: "Reference"}]);
});
