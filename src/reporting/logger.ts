import {isAIMessage} from "@langchain/core/messages";

import type {AgentResult} from "../agent/agent.js";
import {MODEL_NAME} from "../config.js";
import {calculateCost, getTokenUsage} from "./usage.js";

export function logAgentResult(
    result: AgentResult,
    duration: number,
): void {
    const usage = getTokenUsage(result);
    const cost = calculateCost(usage);

    console.log("\n╔══════════ AGENT EXECUTION (CUMULATIVE) ══════════╗");

    console.log(`\n🤖 Modelo: ${MODEL_NAME}`);
    console.log(`⏱️ Duração: ${duration}ms`);
    console.log(`📨 Total de mensagens: ${result.messages.length}`);

    console.log("\n──────── TOKENS ────────");
    console.log(`📥 Input tokens:  ${usage.inputTokens}`);
    console.log(`📤 Output tokens: ${usage.outputTokens}`);
    console.log(`🔢 Total tokens:  ${usage.totalTokens}`);

    console.log("\n──────── COSTS (USD) ────────");
    console.log(`💵 Input cost:  $${cost.inputCost.toFixed(8)}`);
    console.log(`💵 Output cost: $${cost.outputCost.toFixed(8)}`);
    console.log(`💰 Total cost:  $${cost.totalCost.toFixed(8)}`);

    console.log("\n──────── MESSAGES ────────");

    for (const [index, message] of result.messages.entries()) {
        console.log(`\n📨 Message ${index + 1} (${message.getType()})`);

        if (message.content) {
            console.log("💬 Content:", message.content);
        }

        if (isAIMessage(message) && message.tool_calls?.length) {
            for (const call of message.tool_calls) {
                console.log(`🔧 Tool: ${call.name}`);
                console.log("📦 Args:", call.args);
            }
        }

        if (isAIMessage(message) && message.usage_metadata) {
            console.log("📊 Token usage:", message.usage_metadata);
        }
    }

    console.log("\n╚══════════════════════════════════════╝\n");
}
