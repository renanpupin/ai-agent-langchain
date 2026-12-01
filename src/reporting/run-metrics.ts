import {performance} from "node:perf_hooks";
import {BaseCallbackHandler} from "@langchain/core/callbacks/base";
import {isAIMessage, isBaseMessage} from "@langchain/core/messages";
import type {LLMResult} from "@langchain/core/outputs";
import {PRICE_INPUT_PER_1M, PRICE_OUTPUT_PER_1M} from "../config.js";

export type RunMetrics = {
    durationMs: number;
    modelCalls: number;
    measuredModelCalls: number;
    inputTokens: number | null;
    outputTokens: number | null;
    estimatedCostUsd: number | null;
};

export function createRunMetrics(
    prices = {input: PRICE_INPUT_PER_1M, output: PRICE_OUTPUT_PER_1M},
    clock = () => performance.now(),
) {
    const start = clock();
    let calls = 0;
    let measured = 0;
    let input = 0;
    let output = 0;
    class UsageHandler extends BaseCallbackHandler {
        name = "run-metrics";
        constructor() { super({_awaitHandler: true}); }

        override handleLLMEnd(result: LLMResult) {
            calls++;
            const generation = result.generations[0]?.[0];
            if (!generation || !("message" in generation) || !isBaseMessage(generation.message) || !isAIMessage(generation.message)) return;
            const usage = generation.message.usage_metadata;
            if (!usage || !Number.isFinite(usage.input_tokens) || !Number.isFinite(usage.output_tokens)
                || usage.input_tokens < 0 || usage.output_tokens < 0) return;
            measured++;
            input += usage.input_tokens;
            output += usage.output_tokens;
        }

        override handleLLMError() {
            calls++;
        }
    }

    return {
        callbacks: [new UsageHandler()],
        getMetrics: (): RunMetrics => ({
            durationMs: Math.max(0, Math.round(clock() - start)),
            modelCalls: calls,
            measuredModelCalls: measured,
            inputTokens: measured ? input : null,
            outputTokens: measured ? output : null,
            estimatedCostUsd: calls > 0 && measured === calls
                && Number.isFinite(prices.input) && prices.input > 0
                && Number.isFinite(prices.output) && prices.output > 0
                ? (input * prices.input + output * prices.output) / 1_000_000 : null,
        }),
    };
}
