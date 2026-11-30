import {randomUUID} from "node:crypto";
import {DeepEvalCallbackHandler} from "deepeval/integrations/langchain";
import {EvaluationDataset, Golden} from "deepeval/dataset";
import {PlanAdherenceMetric, StepEfficiencyMetric, TaskCompletionMetric} from "deepeval/metrics";

import {agent} from "../agent/agent.js";
import {logAgentResult} from "../reporting/logger.js";

export async function runEvaluation(startTime: number): Promise<void> {
    const inputs = ["What is 8 multiplied by 6?", "What is 7 multiplied by 9?"];

    const ask = (inputContent: string, threadId: string) =>
        agent.invoke(
            {
                messages: [
                    {
                        role: "user",
                        content: inputContent,
                    },
                ],
            },
            {
                configurable: {thread_id: threadId},
                callbacks: [new DeepEvalCallbackHandler({
                    name: "math-agent",
                    tags: ["langchain", "math"],
                    metadata: {team: "support"},
                })],
            },
        );

    const dataset = new EvaluationDataset({
        goldens: inputs.map(input => new Golden({input})),
    });

    for await (const golden of dataset.evalsIterator({
        metrics: [
            new TaskCompletionMetric(),
            new StepEfficiencyMetric(),
            new PlanAdherenceMetric(),
        ],
    })) {
        const result = await ask((golden as Golden).input, randomUUID());
        const duration = Date.now() - startTime;

        logAgentResult(result, duration);
        console.log("✅ Ask finished!");
    }
}
