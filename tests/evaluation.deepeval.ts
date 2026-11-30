import "dotenv/config";

import assert from "node:assert/strict";
import {randomUUID} from "node:crypto";
import {test} from "node:test";
import {EvaluationDataset, Golden} from "deepeval/dataset";
import {DeepEvalCallbackHandler} from "deepeval/integrations/langchain";
import {PlanAdherenceMetric, StepEfficiencyMetric, TaskCompletionMetric} from "deepeval/metrics";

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
