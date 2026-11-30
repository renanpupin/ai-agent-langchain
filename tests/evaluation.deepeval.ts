import "dotenv/config";

import assert from "node:assert/strict";
import {randomUUID} from "node:crypto";
import {test} from "node:test";
import {isToolMessage} from "@langchain/core/messages";
import {EvaluationDataset, Golden} from "deepeval/dataset";
import {DeepEvalCallbackHandler} from "deepeval/integrations/langchain";
import {ContextualPrecisionMetric, FaithfulnessMetric, PlanAdherenceMetric, StepEfficiencyMetric, TaskCompletionMetric} from "deepeval/metrics";
import {LLMTestCase} from "deepeval/test-case";
import * as z from "zod";

import {agent} from "../src/agent/agent.js";
import {ask} from "../src/agent/conversation.js";

test("DeepEval evaluates each multiplication independently", {timeout: 300_000}, async () => {
    const dataset = new EvaluationDataset({
        goldens: [
            new Golden({input: "What is 8 multiplied by 6?", expectedOutput: "48"}),
            new Golden({input: "What is 7 multiplied by 9?", expectedOutput: "63"}),
        ],
    });

    for await (const golden of dataset.evalsIterator({
        metrics: [
            new TaskCompletionMetric(),
            new StepEfficiencyMetric(),
            new PlanAdherenceMetric(),
        ],
    })) {
        assert.ok(golden instanceof Golden);
        assert.ok(golden.expectedOutput);

        const result = await ask(agent, golden.input, randomUUID(), [
            new DeepEvalCallbackHandler({
                name: "math-agent",
                tags: ["langchain", "math"],
                metadata: {team: "support"},
            }),
        ]);
        const answer = result.messages.at(-1)?.content;
        assert.ok(typeof answer === "string", "The agent must return a text answer");
        assert.match(answer, new RegExp(`\\b${golden.expectedOutput}\\b`));
    }

    assert.equal(dataset.evalResults.length, 2, "Each golden must produce an evaluated trace");
    for (const result of dataset.evalResults) {
        assert.equal(result.metricsData?.length, 3, "All three metrics must be evaluated");
        for (const metric of result.metricsData ?? []) {
            assert.equal(metric.skipped, false, `${metric.name} was skipped`);
            assert.equal(metric.success, true, `${metric.name}: ${metric.reason ?? metric.error ?? "failed"}`);
        }
        assert.equal(result.success, true, `DeepEval failed for: ${result.input}`);
    }
});

test("DeepEval evaluates retrieved context and grounded answers", {timeout: 300_000}, async () => {
    const cases = [
        {
            input: "Use keyword search to explain the distributive property of multiplication.",
            expectedOutput: "The distributive property says a × (b + c) = (a × b) + (a × c).",
            expectedDocumentId: "distributive-property",
            expectedTool: "retrieve_math_knowledge",
        },
        {
            input: "Use semantic search: how do you multiply a number by a sum by handling each term separately?",
            expectedOutput: "The distributive property says a × (b + c) = (a × b) + (a × c).",
            expectedDocumentId: "distributive-property",
            expectedTool: "retrieve_math_semantically",
        },
        {
            input: "Use semantic search: does reversing the order of factors change their product?",
            expectedOutput: "The commutative property says reversing the order of factors does not change their product.",
            expectedDocumentId: "commutative-property",
            expectedTool: "retrieve_math_semantically",
        },
        {
            input: "Use the persistent local LanceDB database to explain how regrouping factors affects their product.",
            expectedOutput: "The associative property says regrouping factors does not change their product.",
            expectedDocumentId: "associative-property",
            expectedTool: "retrieve_math_from_lancedb",
        },
    ];
    const documentsSchema = z.array(z.object({
        id: z.string(),
        title: z.string(),
        content: z.string(),
    })).min(1);

    for (const example of cases) {
        const result = await ask(agent, example.input, randomUUID(), [
            new DeepEvalCallbackHandler({name: "math-agent-rag", tags: ["langchain", "rag"]}),
        ]);
        const toolMessage = result.messages.find(message =>
            isToolMessage(message) && message.name === example.expectedTool,
        );
        assert.ok(toolMessage, `The agent must call ${example.expectedTool}`);
        assert.ok(typeof toolMessage.content === "string", "The retrieval tool must return text");
        const documents = documentsSchema.parse(JSON.parse(toolMessage.content));
        assert.equal(documents[0].id, example.expectedDocumentId, "The relevant document must rank first");

        const answer = result.messages.at(-1)?.content;
        assert.ok(typeof answer === "string", "The agent must return a text answer");
        const testCase = new LLMTestCase({
            input: example.input,
            actualOutput: answer,
            expectedOutput: example.expectedOutput,
            retrievalContext: documents.map(document => document.content),
        });

        for (const metric of [
            new ContextualPrecisionMetric({threshold: 0.7}),
            new FaithfulnessMetric({threshold: 0.7}),
        ]) {
            await metric.measure(testCase);
            assert.equal(metric.isSuccessful(), true, `${metric.name}: ${metric.reason ?? metric.error ?? "failed"}`);
        }
    }
});
