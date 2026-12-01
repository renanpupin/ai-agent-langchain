import {modelCallLimitMiddleware, toolCallLimitMiddleware} from "langchain";

export const MAX_MULTIPLICAND = 1_000_000;
export const MAX_MODEL_CALLS_PER_RUN = 5;
export const MAX_TOOL_CALLS_PER_RUN = 6;

export function createGuardrails() {
    return [
        modelCallLimitMiddleware({runLimit: MAX_MODEL_CALLS_PER_RUN, exitBehavior: "error"}),
        toolCallLimitMiddleware({runLimit: MAX_TOOL_CALLS_PER_RUN, exitBehavior: "error"}),
    ] as const;
}
