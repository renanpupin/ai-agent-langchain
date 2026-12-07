import assert from "node:assert/strict";
import {test} from "node:test";
import {AIMessage} from "@langchain/core/messages";
import {CallbackManager} from "@langchain/core/callbacks/manager";
import {FakeListChatModel} from "@langchain/core/utils/testing";
import {createAgent} from "langchain";

import {createRagWorkflow} from "../src/agent/rag/workflow.js";
import {evaluationConfig} from "../src/agent/rag/config.js";
import {createReviewedRetrievalTool} from "../src/agent/tools/retrieve-math-with-review.js";
import {createChatEvents, type ChatEvent} from "../src/reporting/chat-events.js";
import {createRunMetrics} from "../src/reporting/run-metrics.js";
import {createRetrievalSources} from "../src/server/retrieval-sources.js";
import {createRagEvents} from "../src/reporting/rag-events.js";
import {createChatHandlers} from "../src/server/chat-handlers.js";
import {createChatServer} from "../src/server/api.js";
import {AnnotationStore} from "../src/agent/annotations/store.js";
import type {MathAgent} from "../src/agent/create-agent.js";
import {invokeReviewedTool} from "./reviewed-tool-runner.js";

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
    const rag = createRagEvents();
    const agent = createAgent({model: new AgentModel({responses: ["unused"]}), tools: [retrieval]});
    const result = await agent.invoke({messages: [{role: "user", content: "private question"}]}, {
        callbacks: [...logger.callbacks, ...metrics.callbacks, ...sources.callbacks, ...rag.callbacks],
    });
    assert.equal(result.messages.at(-1)?.text, "done");
    assert.deepEqual(sources.getSources(), [{id: "d", title: "Reference"}]);
    assert.equal(events.filter(event => event.event === "tool.requested").length, 1);
    assert.equal(events.filter(event => event.event === "tool.started").length, 1);
    assert.equal(events.filter(event => event.event === "tool.completed").length, 1);
    assert.equal(metrics.getMetrics().modelCalls, 3);
    assert.equal(metrics.getMetrics().inputTokens, 40);
    assert.equal(metrics.getMetrics().outputTokens, 20);
    assert.deepEqual(rag.getSteps().map(({step, attempt, outcome, modelCalls, measuredModelCalls, estimatedCostUsd}) =>
        ({step, attempt, outcome, modelCalls, measuredModelCalls, estimatedCostUsd})), [
        {step: "search", attempt: 1, outcome: "completed", modelCalls: 0, measuredModelCalls: 0, estimatedCostUsd: null},
        {step: "evaluate", attempt: 1, outcome: "completed", modelCalls: 1, measuredModelCalls: 1, estimatedCostUsd: null},
    ]);
    assert.ok(rag.getSteps().every(step => step.durationMs >= 0));
    assert.doesNotMatch(JSON.stringify(rag.getSteps()), /private|document|schema/);
    assert.doesNotMatch(JSON.stringify(events), /private|schema/);
});

test("workflow stages reach the chat API in order and do not leak across turns", async t => {
    class AgentModel extends FakeListChatModel {
        calls = 0;
        override bindTools(): this { return this; }
        override async _generate() {
            const message = ++this.calls === 1
                ? new AIMessage({content: "", tool_calls: [{name: "retrieve_math_with_review", args: {query: "private question"}, id: "rag", type: "tool_call"}]})
                : new AIMessage("done");
            return {generations: [{message, text: message.text}]};
        }
    }
    let search = 0;
    const workflow = createRagWorkflow({
        search: () => [{id: String(++search), title: "Reference", content: "private document"}],
        evaluate: ({documents, attempt}) => ({
            assessments: documents.map(({id}) => ({id, relevant: true})),
            sufficient: attempt === 2,
        }),
        reformulate: () => "new private query",
    });
    const agent = createAgent({
        model: new AgentModel({responses: ["unused"]}),
        tools: [createReviewedRetrievalTool(async () => workflow)],
    }) as unknown as MathAgent;
    const handlers = createChatHandlers(agent, new AnnotationStore());
    const server = createChatServer(handlers.chat, handlers.review);
    t.after(() => server.close());
    const session = await server.inject({method: "POST", url: "/api/sessions", headers: {host: "localhost"}, payload: {}});
    const {sessionId} = session.json();
    const chat = () => server.inject({method: "POST", url: "/api/chat", headers: {host: "localhost"}, payload: {sessionId, message: "question"}});
    const response = await chat();
    assert.equal(response.statusCode, 200);
    const body = response.json();
    assert.equal(body.answer, "done");
    assert.deepEqual(body.sources, [{id: "1", title: "Reference"}, {id: "2", title: "Reference"}]);
    assert.deepEqual(body.ragSteps.map((step: {step: string; attempt: number}) => [step.step, step.attempt]), [
        ["search", 1], ["evaluate", 1], ["reformulate", 1], ["search", 2], ["evaluate", 2],
    ]);
    assert.ok(body.ragSteps.every((step: {estimatedCostUsd: number | null}) => step.estimatedCostUsd === null));
    assert.doesNotMatch(JSON.stringify(body.ragSteps), /private/);
    const next = await chat();
    assert.equal(next.statusCode, 200);
    assert.equal(next.json().ragSteps, undefined);
});

test("failed stages are reported without changing errors or exposing error content", async () => {
    const rag = createRagEvents();
    const workflow = createRagWorkflow({
        search: () => [{id: "d", content: "private"}],
        evaluate: () => { throw new Error("sensitive error"); },
        reformulate: () => "unused",
    });
    await assert.rejects(workflow.run("private question", {callbacks: rag.callbacks}), /sensitive error/);
    assert.deepEqual(rag.getSteps().map(({step, outcome}) => [step, outcome]), [["search", "completed"], ["evaluate", "failed"]]);
    assert.doesNotMatch(JSON.stringify(rag.getSteps()), /private|sensitive/);
});

test("event dispatch failures warn without sensitive details or changing workflow outcome", async () => {
    const originalDispatch = CallbackManager.prototype.handleCustomEvent;
    const originalWarn = console.warn;
    const warnings: string[] = [];
    CallbackManager.prototype.handleCustomEvent = async () => { throw new Error("sensitive dispatch detail"); };
    console.warn = (...args: unknown[]) => { warnings.push(args.join(" ")); };
    try {
        const workflow = createRagWorkflow({
            search: () => [{id: "d", content: "private"}],
            evaluate: () => ({assessments: [{id: "d", relevant: true}], sufficient: true}),
            reformulate: () => "unused",
        });
        const result = await workflow.run("private question", {callbacks: createRagEvents().callbacks});
        assert.equal(result.status, "sufficient");
        assert.deepEqual(warnings.map(warning => JSON.parse(warning)), [
            {event: "rag.step_event_dispatch_failed", step: "search"},
            {event: "rag.step_event_dispatch_failed", step: "evaluate"},
        ]);
        assert.doesNotMatch(JSON.stringify(warnings), /private|sensitive/);
    } finally {
        CallbackManager.prototype.handleCustomEvent = originalDispatch;
        console.warn = originalWarn;
    }
});

test("empty searches, concurrent workflows and incomplete usage stay isolated", async () => {
    const model = new FakeListChatModel({responses: ["rewritten"]});
    const workflow = createRagWorkflow({
        search: () => [],
        evaluate: () => { throw new Error("not called"); },
        reformulate: async (_input, config) => (await model.invoke("prompt", config)).text,
    });
    const first = createRagEvents();
    const second = createRagEvents();
    await Promise.all([
        workflow.run("question one", {callbacks: first.callbacks}),
        workflow.run("question two", {callbacks: second.callbacks}),
    ]);
    for (const collector of [first, second]) {
        const steps = collector.getSteps();
        assert.deepEqual(steps.map(({step}) => step), ["search", "evaluate", "reformulate", "search", "evaluate"]);
        assert.equal(steps[1].modelCalls, 0);
        assert.equal(steps[2].modelCalls, 1);
        assert.equal(steps[2].measuredModelCalls, 0);
        assert.equal(steps[2].estimatedCostUsd, null);
    }
});

test("API includes stage data on approval and review outcomes", async t => {
    const ragSteps = [{
        step: "search" as const, attempt: 1, outcome: "completed" as const, durationMs: 1,
        modelCalls: 0, measuredModelCalls: 0, estimatedCostUsd: null,
    }];
    const server = createChatServer(
        async () => ({
            kind: "approval", interruptId: "i", toolCallId: "t", toolName: "save_annotation",
            args: {annotation: "note"}, description: "review", ragSteps,
        }),
        async () => ({kind: "partial", saved: true, message: "saved", ragSteps}),
    );
    t.after(() => server.close());
    const session = await server.inject({method: "POST", url: "/api/sessions", headers: {host: "localhost"}, payload: {}});
    const {sessionId} = session.json();
    const chat = await server.inject({method: "POST", url: "/api/chat", headers: {host: "localhost"}, payload: {sessionId, message: "save"}});
    assert.deepEqual(chat.json().ragSteps, ragSteps);
    const review = await server.inject({
        method: "POST", url: "/api/review", headers: {host: "localhost"},
        payload: {sessionId, approvalId: chat.json().approval.approvalId, decision: "approve"},
    });
    assert.deepEqual(review.json().ragSteps, ragSteps);
    assert.equal(review.json().partial.saved, true);
});

test("tool exposes insufficient results as partial, without inventing sources", async () => {
    const workflow = createRagWorkflow({
        search: () => [{id: "d", title: "Reference", content: "document"}],
        evaluate: () => ({assessments: [{id: "d", relevant: true}], sufficient: false}),
        reformulate: () => "same",
    }, {maxSearches: 1});
    const sources = createRetrievalSources();
    const tool = createReviewedRetrievalTool(async () => workflow);
    const result = JSON.parse(await invokeReviewedTool(tool, "question", sources.callbacks));
    assert.equal(result.status, "partial");
    assert.equal(result.searches, 1);
    assert.deepEqual(sources.getSources(), [{id: "d", title: "Reference"}]);
});

test("reviewed retrieval accepts more than two searches without losing returned sources", async () => {
    const sources = createRetrievalSources();
    const tool = createReviewedRetrievalTool(async () => ({
        run: async () => ({
            status: "sufficient", stopReason: "sufficient", question: "question",
            documents: [{id: "d", title: "Reference", content: "document"}],
            sources: [], queries: ["one", "two", "three"], searches: 3, trace: [],
        }),
    }));
    await invokeReviewedTool(tool, "question", sources.callbacks);
    assert.deepEqual(sources.getSources(), [{id: "d", title: "Reference"}]);
});
