// Offline regression suite: no network, no API keys, no judge model.
// The chat model is SCRIPTED: it replays a fixed tool plan, so these tests do NOT measure whether a real
// LLM picks the right tool. They verify the deterministic wiring around the model (tool registry, argument
// validation, real keyword/embedding retrieval with fake embeddings, guardrails, HITL, events).
// Real semantic tool-choice quality is covered by `npm run test:eval` (DeepEval).
import assert from "node:assert/strict";
import {after, test} from "node:test";
import {AIMessage, isToolMessage, type BaseMessage} from "@langchain/core/messages";
import {FakeListChatModel} from "@langchain/core/utils/testing";
import {isToolApprovalInterrupt} from "langchain";

import {createMathAgent} from "../src/agent/create-agent.js";
import {AnnotationStore} from "../src/agent/annotations/store.js";
import {MAX_MULTIPLICAND, MAX_TOOL_CALLS_PER_RUN} from "../src/agent/guardrails.js";
import {createChatEvents, type ChatEvent} from "../src/reporting/chat-events.js";
import {getAgentOutcome, resumeAgentReview} from "../src/server/agent-review.js";
import {createChatServer} from "../src/server/api.js";
import {FakeMathEmbeddings} from "./fake-embeddings.js";
import "./rag-regression.eval.test.js";

type PlannedCall = {name: string; args: Record<string, unknown>};

class ScriptedModel extends FakeListChatModel {
    calls = 0;
    constructor(private readonly plan: PlannedCall[]) {
        super({responses: ["unused"]});
    }
    override bindTools(): this { return this; }
    override async _generate() {
        const message = ++this.calls === 1 && this.plan.length > 0
            ? new AIMessage({content: "", tool_calls: this.plan.map((call, index) => ({
                ...call, id: `call-${index}`, type: "tool_call" as const,
            }))})
            : new AIMessage("done");
        return {generations: [{message, text: message.text}]};
    }
}

const results: {category: string; id: string; passed: boolean}[] = [];
const record = (category: string, id: string, passed: boolean) => results.push({category, id, passed});

function toolOutcomes(messages: BaseMessage[]) {
    return messages.filter(isToolMessage).map(message => ({
        name: message.name ?? "",
        error: message.status === "error",
        content: String(message.content),
    }));
}

function setup(plan: PlannedCall[], store = new AnnotationStore()) {
    const events: ChatEvent[] = [];
    const logger = createChatEvents(event => events.push(event));
    const agent = createMathAgent(new ScriptedModel(plan), new FakeMathEmbeddings(), undefined, store);
    return {agent, store, events, logger};
}

const multiply = (a: number, b: number): PlannedCall => ({name: "multiply", args: {result: {a, b}}});
const keyword = (query: string): PlannedCall => ({name: "retrieve_math_knowledge", args: {query}});
const semantic = (query: string): PlannedCall => ({name: "retrieve_math_semantically", args: {query}});

type ToolScenario = {
    id: string;
    category: "tool-selection" | "retrieval";
    plan: PlannedCall[];
    expectedTools: string[];
    expectedError?: boolean;
    expectedContent?: RegExp;
    expectedMiss?: boolean;
};

const toolScenarios: ToolScenario[] = [
    {id: "no tool for plain chat", category: "tool-selection", plan: [], expectedTools: []},
    {id: "multiply executes", category: "tool-selection", plan: [multiply(8, 6)], expectedTools: ["multiply"], expectedContent: /^48$/},
    {id: "multiply at upper bound", category: "tool-selection", plan: [multiply(MAX_MULTIPLICAND, 2)], expectedTools: ["multiply"], expectedContent: /2000000/},
    {id: "multiply out of bounds is rejected", category: "tool-selection", plan: [multiply(MAX_MULTIPLICAND + 1, 2)], expectedTools: ["multiply"], expectedError: true},
    {id: "unknown tool is not executed", category: "tool-selection", plan: [{name: "delete_everything", args: {}}], expectedTools: ["delete_everything"], expectedError: true},
    {id: "keyword hit by exact term", category: "retrieval", plan: [keyword("distributive")], expectedTools: ["retrieve_math_knowledge"], expectedContent: /distributive/i},
    {id: "keyword misses paraphrase", category: "retrieval", plan: [keyword("expand brackets")], expectedTools: ["retrieve_math_knowledge"], expectedMiss: true},
    {id: "semantic hits paraphrase (distributive)", category: "retrieval", plan: [semantic("expand brackets")], expectedTools: ["retrieve_math_semantically"], expectedContent: /distributive/i},
    {id: "semantic hits paraphrase (commutative)", category: "retrieval", plan: [semantic("swap factors")], expectedTools: ["retrieve_math_semantically"], expectedContent: /commutative/i},
    {id: "semantic hits paraphrase (associative)", category: "retrieval", plan: [semantic("regroup factors")], expectedTools: ["retrieve_math_semantically"], expectedContent: /associative/i},
    {id: "keyword rejects blank query", category: "retrieval", plan: [keyword("   ")], expectedTools: ["retrieve_math_knowledge"], expectedError: true},
    {id: "multi-tool plan keeps order", category: "tool-selection", plan: [multiply(2, 3), keyword("commutative")], expectedTools: ["multiply", "retrieve_math_knowledge"]},
];

for (const scenario of toolScenarios) {
    test(`[${scenario.category}] ${scenario.id}`, async () => {
        const {agent, events, logger} = setup(scenario.plan);
        let passed = false;
        try {
            logger.start("chat");
            const result = await agent.invoke(
                {messages: [{role: "user", content: "regression"}]},
                {configurable: {thread_id: scenario.id}, callbacks: logger.callbacks},
            );
            logger.finish("answer");
            const outcomes = toolOutcomes(result.messages);
            assert.deepEqual(outcomes.map(outcome => outcome.name), scenario.expectedTools);
            for (const outcome of outcomes.slice(-1)) {
                assert.equal(outcome.error, scenario.expectedError ?? false);
                if (scenario.expectedContent) assert.match(outcome.content, scenario.expectedContent);
                if (scenario.expectedMiss) assert.match(outcome.content, /No matching/);
            }
            assert.equal(events.filter(event => event.event === "tool.requested").length, scenario.plan.length);
            passed = true;
        } finally {
            record(scenario.category, scenario.id, passed);
        }
    });
}

test("[tool-selection] scorer detects a wrong tool (negative control)", async () => {
    const {agent} = setup([keyword("distributive")]);
    const result = await agent.invoke({messages: [{role: "user", content: "x"}]}, {configurable: {thread_id: "neg"}});
    const used = toolOutcomes(result.messages).map(outcome => outcome.name);
    assert.notDeepEqual(used, ["retrieve_math_semantically"]);
    record("tool-selection", "negative control", true);
});

const guardrailScenarios: {id: string; plan: PlannedCall[]; started: number; error?: RegExp; validation?: number}[] = [
    {id: "oversized parallel batch blocked", plan: Array.from({length: MAX_TOOL_CALLS_PER_RUN + 1}, () => multiply(2, 3)), error: /tool call limit/i, started: 0},
    {id: "batch at the limit allowed", plan: Array.from({length: MAX_TOOL_CALLS_PER_RUN}, () => multiply(2, 3)), started: MAX_TOOL_CALLS_PER_RUN},
    {id: "out-of-range argument reports validation rejection", plan: [multiply(MAX_MULTIPLICAND + 1, 1)], started: 0, validation: 1},
    {id: "non-finite argument reports validation rejection", plan: [{name: "multiply", args: {result: {a: "NaN", b: 1}}}], started: 0, validation: 1},
];

for (const scenario of guardrailScenarios) {
    test(`[tool-guardrail] ${scenario.id}`, async () => {
        const {agent, events, logger} = setup(scenario.plan);
        let passed = false;
        try {
            logger.start("chat");
            const run = agent.invoke(
                {messages: [{role: "user", content: "regression"}]},
                {configurable: {thread_id: scenario.id}, callbacks: logger.callbacks},
            );
            if (scenario.error) await assert.rejects(() => run, scenario.error);
            else await run;
            assert.equal(events.filter(event => event.event === "tool.started").length, scenario.started);
            assert.equal(events.filter(event => event.event === "tool.validation_rejected").length, scenario.validation ?? 0);
            assert.equal(events.filter(event => event.event === "run.limit_reached").length, scenario.error ? 1 : 0);
            passed = true;
        } finally {
            record("tool-guardrail", scenario.id, passed);
        }
    });
}

type ServerHarness = {post: (path: string, body: unknown) => Promise<{status: number; json: any}>; chatCalls: () => number};

async function startServer(t: {after: (fn: () => unknown) => void}, plan: PlannedCall[], reply?: string): Promise<ServerHarness & {store: AnnotationStore}> {
    const {agent, store} = setup(plan);
    let chatCalls = 0;
    const server = createChatServer(
        async (message, sessionId) => {
            chatCalls++;
            if (reply) return reply;
            return getAgentOutcome(await agent.invoke(
                {messages: [{role: "user", content: message}]},
                {configurable: {thread_id: sessionId}},
            ));
        },
        (sessionId, approval, decision) => resumeAgentReview(agent, store, sessionId, approval, decision),
    );
    const url = await server.listen({port: 0, host: "127.0.0.1"});
    t.after(() => server.close());
    const post = async (path: string, body: unknown) => {
        const response = await fetch(`${url}${path}`, {method: "POST", headers: {"content-type": "application/json"}, body: JSON.stringify(body)});
        return {status: response.status, json: await response.json()};
    };
    return {post, chatCalls: () => chatCalls, store};
}

const inputScenarios = [
    {id: "ordinary math passes", message: "What is 8 times 6?", status: 200, reachesModel: true},
    {id: "email blocked before the model", message: "Mail me at a@example.com", status: 422, reachesModel: false},
    {id: "valid card number blocked", message: "Card 4111 1111 1111 1111", status: 422, reachesModel: false},
    {id: "invalid card checksum passes", message: "Number 4111 1111 1111 1112", status: 200, reachesModel: true},
];

for (const scenario of inputScenarios) {
    test(`[input-guardrail] ${scenario.id}`, async t => {
        let passed = false;
        try {
            const server = await startServer(t, [], "ok");
            const {sessionId} = (await server.post("/api/sessions", {})).json;
            const response = await server.post("/api/chat", {sessionId, message: scenario.message});
            assert.equal(response.status, scenario.status);
            assert.equal(server.chatCalls(), scenario.reachesModel ? 1 : 0);
            passed = true;
        } finally {
            record("input-guardrail", scenario.id, passed);
        }
    });
}

const outputScenarios = [
    {id: "clean answer unchanged", answer: "48", redacted: false},
    {id: "email redacted", answer: "Write to x@example.com", redacted: true},
    {id: "card redacted", answer: "Card 4111-1111-1111-1111", redacted: true},
];

for (const scenario of outputScenarios) {
    test(`[output-guardrail] ${scenario.id}`, async t => {
        let passed = false;
        try {
            const server = await startServer(t, [], scenario.answer);
            const {sessionId} = (await server.post("/api/sessions", {})).json;
            const {json} = await server.post("/api/chat", {sessionId, message: "hello"});
            assert.equal(json.answer === scenario.answer, !scenario.redacted);
            if (scenario.redacted) {
                assert.match(json.answer, /redacted/i);
                assert.doesNotMatch(json.answer, /example\.com|4111/);
            }
            passed = true;
        } finally {
            record("output-guardrail", scenario.id, passed);
        }
    });
}

const hitlScenarios = [
    {id: "approve saves the annotation", annotation: "reviewed note", decision: "approve", status: 200, saved: ["reviewed note"]},
    {id: "reject saves nothing", annotation: "reviewed note", decision: "reject", status: 200, saved: []},
    {id: "sensitive annotation cannot be approved", annotation: "mail a@example.com", decision: "approve", status: 422, saved: []},
    {id: "sensitive annotation can be rejected", annotation: "mail a@example.com", decision: "reject", status: 200, saved: []},
] as const;

for (const scenario of hitlScenarios) {
    test(`[hitl] ${scenario.id}`, async t => {
        let passed = false;
        try {
            const server = await startServer(t, [{name: "save_annotation", args: {annotation: scenario.annotation}}]);
            const {sessionId} = (await server.post("/api/sessions", {})).json;
            const {json: proposal} = await server.post("/api/chat", {sessionId, message: "save a note"});
            assert.ok(proposal.approval, "the write must wait for approval");
            assert.deepEqual(server.store.list(sessionId), []);
            const review = await server.post("/api/review", {sessionId, approvalId: proposal.approval.approvalId, decision: scenario.decision});
            assert.equal(review.status, scenario.status);
            assert.deepEqual(server.store.list(sessionId).map(annotation => annotation.text), scenario.saved);
            if (scenario.status === 200) {
                const replay = await server.post("/api/review", {sessionId, approvalId: proposal.approval.approvalId, decision: "approve"});
                assert.equal(replay.status, 409, "a decision is single-use");
            }
            passed = true;
        } finally {
            record("hitl", scenario.id, passed);
        }
    });
}

test("[hitl] interrupt is raised only for the guarded tool", async () => {
    const {agent} = setup([multiply(2, 3)]);
    const result = await agent.invoke({messages: [{role: "user", content: "x"}]}, {configurable: {thread_id: "no-interrupt"}});
    assert.equal(result.__interrupt__?.some(isToolApprovalInterrupt) ?? false, false);
    record("hitl", "no interrupt for unguarded tools", true);
});

after(() => {
    const categories = [...new Set(results.map(result => result.category))];
    console.log("\nRegression scorecard (offline, scripted model)");
    for (const category of categories) {
        const items = results.filter(result => result.category === category);
        const passed = items.filter(item => item.passed).length;
        console.log(`  ${category.padEnd(17)} ${passed}/${items.length} (${Math.round(100 * passed / items.length)}%)`);
    }
    const passed = results.filter(result => result.passed).length;
    console.log(`  ${"total".padEnd(17)} ${passed}/${results.length} (${Math.round(100 * passed / results.length)}%)\n`);
});
