import {BaseCallbackHandler} from "@langchain/core/callbacks/base";

export const RAG_STEP_EVENT = "rag.step_finished";

export type RagStepEvent = {
    step: "search" | "evaluate" | "reformulate";
    attempt: number;
    outcome: "completed" | "failed";
    durationMs: number;
    modelCalls: number;
    measuredModelCalls: number;
    estimatedCostUsd: number | null;
};

export function createRagEvents() {
    const steps: RagStepEvent[] = [];
    class RagEvents extends BaseCallbackHandler {
        name = "rag-step-events";
        constructor() { super({_awaitHandler: true}); }

        override handleCustomEvent(name: string, data: unknown) {
            if (name !== RAG_STEP_EVENT || typeof data !== "object" || data === null) return;
            const event = data as RagStepEvent;
            if (!["search", "evaluate", "reformulate"].includes(event.step)
                || !["completed", "failed"].includes(event.outcome)
                || !Number.isInteger(event.attempt) || event.attempt < 1
                || !Number.isFinite(event.durationMs) || event.durationMs < 0
                || !Number.isInteger(event.modelCalls) || event.modelCalls < 0
                || !Number.isInteger(event.measuredModelCalls) || event.measuredModelCalls < 0
                || event.measuredModelCalls > event.modelCalls
                || !(event.estimatedCostUsd === null || (Number.isFinite(event.estimatedCostUsd) && event.estimatedCostUsd >= 0))) return;
            steps.push({
                step: event.step, attempt: event.attempt, outcome: event.outcome,
                durationMs: event.durationMs, modelCalls: event.modelCalls,
                measuredModelCalls: event.measuredModelCalls, estimatedCostUsd: event.estimatedCostUsd,
            });
        }
    }
    return {callbacks: [new RagEvents()], getSteps: () => [...steps]};
}
