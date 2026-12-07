// Offline regression: real keyword search and graph, scripted relevance/rewrite and answers.
// Gold labels are an oracle for graph wiring, not a measurement of model judgment.
import assert from "node:assert/strict";
import {after, test} from "node:test";
import {invokeReviewedTool} from "./reviewed-tool-runner.js";

import {retrieveMathDocumentsByKeyword} from "../src/agent/knowledge/retrieve-by-keyword.js";
import {createRagWorkflow} from "../src/agent/rag/workflow.js";
import type {RagStatus, RagStopReason, RagWorkflowResult} from "../src/agent/rag/types.js";
import {createReviewedRetrievalTool} from "../src/agent/tools/retrieve-math-with-review.js";
import {createRetrievalSources} from "../src/server/retrieval-sources.js";
import {scoreAnswerCoverage, scoreClaims, scoreRetrieval} from "./rag-evaluation-metrics.js";

type Scenario = {
    id: string;
    question: string;
    relevantIds: string[];
    rewrite: string;
    sufficientWhenCovered: boolean;
    status: RagStatus;
    stopReason: RagStopReason;
    searches: number;
    rawPrecision: number;
    expectedAnswerClaims: string[];
    answerClaims: string[];
};

const scenarios: Scenario[] = [
    {
        id: "direct distributive", question: "Explain the distributive property.",
        relevantIds: ["distributive-property"], rewrite: "unused", sufficientWhenCovered: true,
        status: "sufficient", stopReason: "sufficient", searches: 1, rawPrecision: 1,
        expectedAnswerClaims: ["a × (b + c) = (a × b) + (a × c)"],
        answerClaims: ["a × (b + c) = (a × b) + (a × c)"],
    },
    {
        id: "paraphrase requires rewrite", question: "How do you expand brackets?",
        relevantIds: ["distributive-property"], rewrite: "distributive", sufficientWhenCovered: true,
        status: "sufficient", stopReason: "sufficient", searches: 2, rawPrecision: 1,
        expectedAnswerClaims: ["Multiplication distributes over addition"],
        answerClaims: ["Multiplication distributes over addition"],
    },
    {
        id: "two relevant properties", question: "Explain commutative and associative properties.",
        relevantIds: ["commutative-property", "associative-property"], rewrite: "unused", sufficientWhenCovered: true,
        status: "sufficient", stopReason: "sufficient", searches: 1, rawPrecision: 1,
        expectedAnswerClaims: ["a × b = b × a", "(a × b) × c = a × (b × c)"],
        answerClaims: ["a × b = b × a", "(a × b) × c = a × (b × c)"],
    },
    {
        id: "accumulate across searches", question: "Explain distributive multiplication and how to swap factors.",
        relevantIds: ["distributive-property", "commutative-property"], rewrite: "commutative", sufficientWhenCovered: true,
        status: "sufficient", stopReason: "sufficient", searches: 2, rawPrecision: 1,
        expectedAnswerClaims: ["Multiplication distributes over addition", "a × b = b × a"],
        answerClaims: ["Multiplication distributes over addition", "a × b = b × a"],
    },
    {
        id: "filter irrelevant keyword hit", question: "Does the distributive property imply commutative multiplication? Explain distribution only.",
        relevantIds: ["distributive-property"], rewrite: "unused", sufficientWhenCovered: true,
        status: "sufficient", stopReason: "sufficient", searches: 1, rawPrecision: 0.5,
        expectedAnswerClaims: ["Multiplication distributes over addition"],
        answerClaims: ["Multiplication distributes over addition"],
    },
    {
        id: "partial evidence is not sufficient", question: "Explain distributive multiplication and prime numbers.",
        relevantIds: ["distributive-property"], rewrite: "prime number", sufficientWhenCovered: false,
        status: "partial", stopReason: "no_new_documents", searches: 2, rawPrecision: 1,
        expectedAnswerClaims: [], answerClaims: [],
    },
    {
        id: "unsupported question", question: "What is a prime number?",
        relevantIds: [], rewrite: "prime number", sufficientWhenCovered: false,
        status: "not_found", stopReason: "no_new_documents", searches: 2, rawPrecision: 1,
        expectedAnswerClaims: [], answerClaims: [],
    },
];

const results: {id: string; passed: boolean}[] = [];

for (const scenario of scenarios) {
    test(`[agentic-rag regression] ${scenario.id}`, async () => {
        let passed = false;
        try {
            const rawIds: string[] = [];
            const relevant = new Set(scenario.relevantIds);
            const workflow = createRagWorkflow({
                search: query => {
                    const documents = retrieveMathDocumentsByKeyword(query);
                    rawIds.push(...documents.map(document => document.id));
                    return documents;
                },
                evaluate: ({documents, acceptedDocuments}) => ({
                    assessments: documents.map(document => ({id: document.id, relevant: relevant.has(document.id)})),
                    sufficient: scenario.sufficientWhenCovered && scenario.relevantIds.every(id =>
                        [...acceptedDocuments, ...documents].some(document => document.id === id)),
                }),
                reformulate: () => scenario.rewrite,
            });
            const sources = createRetrievalSources();
            let detailed: RagWorkflowResult | undefined;
            const tool = createReviewedRetrievalTool(async () => ({
                run: async (query, config) => detailed = await workflow.run(query, config),
            }));
            const result = JSON.parse(await invokeReviewedTool(tool, scenario.question, sources.callbacks));

            assert.equal(result.status, scenario.status);
            assert.equal(result.searches, scenario.searches);
            const returnedIds = result.documents.map((document: {id: string}) => document.id);
            assert.deepEqual(new Set(returnedIds), relevant);
            assert.deepEqual(new Set(sources.getSources().map(source => source.id)), relevant);
            const raw = scoreRetrieval(rawIds, scenario.relevantIds);
            const returned = scoreRetrieval(returnedIds, scenario.relevantIds);
            assert.equal(raw.precision, scenario.rawPrecision);
            assert.equal(raw.recall, relevant.size ? 1 : undefined);
            assert.equal(returned.precision, 1);
            assert.equal(returned.recall, relevant.size ? 1 : undefined);
            let answerCoverage: number | undefined;
            let faithfulness: number | undefined;
            if (scenario.answerClaims.length) {
                const scriptedAnswer = scenario.answerClaims.join(". ");
                answerCoverage = scoreAnswerCoverage(scriptedAnswer, scenario.expectedAnswerClaims);
                faithfulness = scoreClaims(scenario.answerClaims, result.documents);
                assert.equal(answerCoverage, 1);
                assert.equal(faithfulness, 1);
            } else {
                assert.notEqual(result.status, "sufficient");
                assert.equal(scoreClaims([], result.documents), undefined);
            }

            assert.equal(detailed?.stopReason, scenario.stopReason);
            console.log(JSON.stringify({
                scenario: scenario.id, rawPrecision: raw.precision, rawRecall: raw.recall ?? null,
                returnedPrecision: returned.precision, returnedRecall: returned.recall ?? null,
                answerCoverage: answerCoverage ?? null, literalFaithfulness: faithfulness ?? null,
            }));
            passed = true;
        } finally {
            results.push({id: scenario.id, passed});
        }
    });
}

test("[agentic-rag regression] metrics reject wrong retrieval, missing and unsupported claims", () => {
    assert.deepEqual(scoreRetrieval(["expected", "irrelevant", "irrelevant"], ["expected", "missing"]), {precision: 0.5, recall: 0.5});
    assert.deepEqual(scoreRetrieval([], ["expected"]), {precision: 1, recall: 0});
    assert.deepEqual(scoreRetrieval(["irrelevant"], []), {precision: 0, recall: undefined});
    const docs = [{id: "d", content: "a × b = b × a"}];
    assert.equal(scoreClaims(["a × b = b × a", "2 + 2 = 5"], docs), 0.5);
    assert.equal(scoreClaims(["2 + 2 = 5"], []), 0);
    assert.equal(scoreAnswerCoverage("a × b = b × a", ["a × b = b × a", "missing"]), 0.5);
});

after(() => {
    const passed = results.filter(result => result.passed).length;
    console.log(`\nAgentic RAG regression (offline, scripted): ${passed}/${results.length} scenarios passed\n`);
});
