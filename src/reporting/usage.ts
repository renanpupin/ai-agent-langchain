import {isAIMessage} from "@langchain/core/messages";

import type {AgentResult} from "../agent/agent.js";
import {PRICE_INPUT_PER_1M, PRICE_OUTPUT_PER_1M} from "../config.js";

export type TokenUsage = {
    inputTokens: number;
    outputTokens: number;
    totalTokens: number;
};

export type AgentCost = {
    inputCost: number;
    outputCost: number;
    totalCost: number;
};

export function getTokenUsage(result: AgentResult): TokenUsage {
    let inputTokens = 0;
    let outputTokens = 0;

    for (const message of result.messages) {
        if (isAIMessage(message) && message.usage_metadata) {
            const usage = message.usage_metadata;

            inputTokens += usage.input_tokens ?? 0;
            outputTokens += usage.output_tokens ?? 0;
        }
    }

    return {
        inputTokens,
        outputTokens,
        totalTokens: inputTokens + outputTokens,
    };
}

export function calculateCost(usage: TokenUsage): AgentCost {
    const inputCost =
        (usage.inputTokens / 1_000_000) * PRICE_INPUT_PER_1M;

    const outputCost =
        (usage.outputTokens / 1_000_000) * PRICE_OUTPUT_PER_1M;

    return {
        inputCost,
        outputCost,
        totalCost: inputCost + outputCost,
    };
}
