import assert from "node:assert/strict";
import {test} from "node:test";
import {AIMessage} from "@langchain/core/messages";

import type {RunnableConfig} from "@langchain/core/runnables";

import {
    createModelRagEvaluator,
    createModelRagReformulator,
    createRagWorkflow,
    RagWorkflowError,
    type RagDocument,
    type RagEvaluatorInput,
} from "../src/agent/rag/index.js";

const doc = (id: string, source?: string): RagDocument => ({id, content: `content ${id}`, title: id, source});

function evaluatorFor(relevant: string[], sufficient: (input: RagEvaluatorInput) => boolean, calls: RagEvaluatorInput[] = []) {
    return (input: RagEvaluatorInput) => {
        calls.push(input);
        return {
            assessments: input.documents.map(d => ({id: d.id, relevant: relevant.includes(d.id)})),
            sufficient: sufficient(input),
            feedback: "need more",
        };
    };
}

test("relevant first search stops without reformulating and returns only relevant docs and their sources", async () => {
    let reformulated = 0;
    const workflow = createRagWorkflow({
        search: () => [doc("a", "s-a"), doc("b", "s-b")],
        evaluate: evaluatorFor(["a"], () => true),
        reformulate: () => { reformulated++; return "x"; },
    });
    const result = await workflow.run("  question \n here ");
    assert.equal(result.status, "sufficient");
    assert.equal(result.question, "question here");
    assert.deepEqual(result.documents.map(d => d.id), ["a"]);
    assert.deepEqual(result.sources, ["s-a"]);
    assert.equal(reformulated, 0);
    assert.equal(result.searches, 1);
    assert.deepEqual(result.trace.map(t => t.step), ["search", "evaluate", "finish"]);
});

test("retries with reformulated query and combines accepted documents across searches", async () => {
    const queries: string[] = [];
    const evalCalls: RagEvaluatorInput[] = [];
    const workflow = createRagWorkflow({
        search: q => { queries.push(q); return q === "q" ? [doc("a", "s-a"), doc("n", "s-n")] : [doc("a", "s-a"), doc("b", "s-b")]; },
        evaluate: evaluatorFor(["a", "b"], input => input.attempt === 2, evalCalls),
        reformulate: input => {
            assert.equal(input.evaluation.feedback, "need more");
            assert.deepEqual(input.previousQueries, ["q"]);
            return "better q";
        },
    });
    const result = await workflow.run("q");
    assert.deepEqual(queries, ["q", "better q"]);
    assert.equal(result.status, "sufficient");
    assert.deepEqual(result.documents.map(d => d.id), ["a", "b"]);
    assert.deepEqual(result.sources, ["s-a", "s-b"]);
    assert.deepEqual(evalCalls[1].documents.map(d => d.id), ["b"]);
    assert.deepEqual(evalCalls[1].acceptedDocuments.map(d => d.id), ["a"]);
    assert.deepEqual(result.trace.map(t => t.step), ["search", "evaluate", "reformulate", "search", "evaluate", "finish"]);
});

test("never exceeds two searches and returns not_found without irrelevant docs or sources", async () => {
    let searches = 0;
    const workflow = createRagWorkflow({
        search: () => { searches++; return [doc(`d${searches}`, "src")]; },
        evaluate: evaluatorFor([], () => false),
        reformulate: input => `q${input.previousQueries.length}`,
    }, {maxSearches: 10 - 8});
    const result = await workflow.run("q");
    assert.equal(searches, 2);
    assert.equal(result.status, "not_found");
    assert.equal(result.stopReason, "max_searches");
    assert.deepEqual(result.documents, []);
    assert.deepEqual(result.sources, []);
    assert.throws(() => createRagWorkflow({search: () => [], evaluate: () => ({}), reformulate: () => ""}, {maxSearches: 3}), RagWorkflowError);
});

test("partial status when relevant docs exist but are never judged sufficient", async () => {
    const workflow = createRagWorkflow({
        search: q => [doc(q === "q" ? "a" : "b", q)],
        evaluate: evaluatorFor(["a"], () => false),
        reformulate: () => "q2",
    });
    const result = await workflow.run("q");
    assert.equal(result.status, "partial");
    assert.deepEqual(result.documents.map(d => d.id), ["a"]);
    assert.deepEqual(result.sources, ["q"]);
});

test("model claiming sufficiency with zero relevant documents is overridden", async () => {
    const workflow = createRagWorkflow({
        search: () => [doc("a")],
        evaluate: evaluatorFor([], () => true),
        reformulate: () => "again",
    });
    const result = await workflow.run("q");
    assert.equal(result.status, "not_found");
    assert.equal(result.searches, 2);
});

test("stops when reformulation repeats a query or search yields nothing new", async () => {
    const repeated = await createRagWorkflow({
        search: () => [doc("a")],
        evaluate: evaluatorFor([], () => false),
        reformulate: () => "Q",
    }).run("q");
    assert.equal(repeated.stopReason, "no_new_query");
    assert.equal(repeated.searches, 1);

    let reformulated = 0;
    const empty = await createRagWorkflow({
        search: () => [],
        evaluate: () => { throw new Error("must not be called"); },
        reformulate: () => { reformulated++; return "x"; },
    }).run("q");
    assert.equal(empty.stopReason, "no_new_documents");
    assert.equal(empty.status, "not_found");
    assert.equal(reformulated, 1);
    assert.equal(empty.searches, 2);
});

test("limits query length, documents per search and returned documents", async () => {
    const many = ["a", "b", "c", "d"].map(id => doc(id));
    const result = await createRagWorkflow({
        search: () => many,
        evaluate: evaluatorFor(["a", "b", "c", "d"], () => true),
        reformulate: () => "x",
    }, {maxDocumentsPerSearch: 3, maxReturnedDocuments: 2}).run("q");
    assert.deepEqual(result.documents.map(d => d.id), ["a", "b"]);
    assert.equal(result.status, "partial");
    assert.equal(result.stopReason, "truncated");

    const workflow = createRagWorkflow({search: () => [], evaluate: () => ({}), reformulate: () => "x"}, {maxQueryLength: 5});
    await assert.rejects(workflow.run("too long query"), /exceeds 5/);
});

test("rejects empty queries without calling dependencies", async () => {
    let called = false;
    const workflow = createRagWorkflow({search: () => { called = true; return []; }, evaluate: () => ({}), reformulate: () => "x"});
    for (const input of ["", "   \n\t"]) {
        await assert.rejects(workflow.run(input), (e: unknown) => e instanceof RagWorkflowError && e.step === "input");
    }
    assert.equal(called, false);

    const blank = createRagWorkflow({
        search: () => [doc("a")],
        evaluate: evaluatorFor([], () => false),
        reformulate: () => "  ",
    });
    await assert.rejects(blank.run("q"), (e: unknown) => e instanceof RagWorkflowError && e.step === "reformulate");
});

test("explicit errors for failing search, malformed or inconsistent evaluation", async () => {
    const base = {search: () => [doc("a")], reformulate: () => "x"};
    const cause = new Error("boom");
    await assert.rejects(
        createRagWorkflow({...base, search: () => { throw cause; }, evaluate: () => ({})}).run("q"),
        (e: unknown) => e instanceof RagWorkflowError && e.step === "search" && e.cause === cause,
    );
    for (const bad of [
        null,
        {assessments: [{id: "a", relevant: "yes"}], sufficient: true},
        {assessments: [], sufficient: true},
        {assessments: [{id: "zzz", relevant: true}], sufficient: true},
        {assessments: [{id: "a", relevant: true}, {id: "a", relevant: true}], sufficient: true},
    ]) {
        await assert.rejects(
            createRagWorkflow({...base, evaluate: () => bad}).run("q"),
            (e: unknown) => e instanceof RagWorkflowError && e.step === "evaluate",
        );
    }
    await assert.rejects(
        createRagWorkflow({...base, search: () => [{id: "", content: "x"}], evaluate: () => ({})}).run("q"),
        (e: unknown) => e instanceof RagWorkflowError && e.step === "search",
    );
});

test("model adapters use withStructuredOutput and propagate config and callbacks", async () => {
    const seen: (RunnableConfig | undefined)[] = [];
    const callbacks = [{handleLLMStart() {}}];
    const evaluatorModel = {
        withStructuredOutput: () => ({
            invoke: async (messages: unknown[], config?: RunnableConfig) => {
                seen.push(config);
                assert.match(JSON.stringify(messages), /untrusted data/);
                return {assessments: [{id: "a", relevant: true, reason: null}], sufficient: true, feedback: null};
            },
        }),
    };
    const reformulatorModel = {
        invoke: async (_: unknown[], config?: RunnableConfig) => { seen.push(config); return {content: "rewritten"}; },
    };
    const config: RunnableConfig = {callbacks, tags: ["rag"], configurable: {thread_id: "t"}};

    const evaluate = createModelRagEvaluator(evaluatorModel);
    const reformulate = createModelRagReformulator(reformulatorModel);
    const result = await createRagWorkflow({
        search: () => [doc("a")],
        evaluate,
        reformulate,
    }).run("q", config);
    assert.equal(result.status, "sufficient");
    assert.equal(seen[0]?.tags?.includes("rag"), true);
    assert.equal(seen[0]?.tags?.includes("purpose:rag-evaluation"), true);
    assert.equal(seen[0]?.metadata?.purpose, "rag-evaluation");
    assert.ok(seen[0]?.callbacks);
    assert.equal(seen[0]?.configurable, undefined);

    const text = await reformulate({question: "q", previousQueries: ["q"], evaluation: {assessments: [], sufficient: false}, acceptedDocuments: []}, config);
    assert.equal(text, "rewritten");
    assert.equal(seen[1]?.tags?.includes("purpose:rag-evaluation"), true);
    assert.equal(seen[1]?.configurable, undefined);
    const blocks = createModelRagReformulator({
        invoke: async () => new AIMessage({content: [{type: "text", text: "new query"}]}),
    });
    assert.equal(await blocks({question: "q", previousQueries: ["q"], evaluation: {assessments: [], sufficient: false}, acceptedDocuments: []}), "new query");
});
