import "dotenv/config";

import {createAgent, tool} from "langchain";
import * as z from "zod";
import {DeepEvalCallbackHandler} from "deepeval/integrations/langchain";
import {EvaluationDataset, Golden} from "deepeval/dataset";
import {PlanAdherenceMetric, StepEfficiencyMetric, TaskCompletionMetric} from "deepeval/metrics";
import {updateCurrentSpan} from "deepeval/tracing";

// ─────────────────────────────────────────────
// 1. CONFIGURAÇÃO DE CUSTOS
// Valores em USD por 1 milhão de tokens.
// Substitua pelos preços oficiais do modelo utilizado.
// ─────────────────────────────────────────────

const MODEL_NAME = "openai:gpt-6.1-sol";

const PRICE_INPUT_PER_1M = 0;  // USD
const PRICE_OUTPUT_PER_1M = 0; // USD

// ─────────────────────────────────────────────
// 2. SCHEMA DA TOOL
// ─────────────────────────────────────────────

const multiplySchema = z.object({
    result: z.object({a: z.number(), b: z.number()}).describe("The result of the calculation"),
});

// ─────────────────────────────────────────────
// 3. TOOL
// ─────────────────────────────────────────────

const multiplyTool = tool(
    (input) => {
        updateCurrentSpan({
            metadata: {operation: "multiply"},
        });

        return input.result.a * input.result.b;
    },
    {
        name: "multiply",
        description: "Multiply two numbers.",
        schema: multiplySchema,
    },
);

// ─────────────────────────────────────────────
// 4. AGENT
// ─────────────────────────────────────────────

const agent = createAgent({
    model: MODEL_NAME,
    tools: [multiplyTool],
    systemPrompt: "Be concise.",
});

// ─────────────────────────────────────────────
// 5. TIPO INFERIDO
// ─────────────────────────────────────────────

type AgentResult = Awaited<ReturnType<typeof agent.invoke>>;

// ─────────────────────────────────────────────
// 6. ESTRUTURA DE CUSTOS
// ─────────────────────────────────────────────

type TokenUsage = {
    inputTokens: number;
    outputTokens: number;
    totalTokens: number;
};

type AgentCost = {
    inputCost: number;
    outputCost: number;
    totalCost: number;
};

// ─────────────────────────────────────────────
// 7. EXTRAIR TOKENS DAS MENSAGENS
// ─────────────────────────────────────────────

function getTokenUsage(result: AgentResult): TokenUsage {
    let inputTokens = 0;
    let outputTokens = 0;

    for (const message of result.messages) {
        // usage_metadata geralmente existe nas mensagens AIMessage.
        if ("usage_metadata" in message && message.usage_metadata) {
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

// ─────────────────────────────────────────────
// 8. CALCULAR CUSTO
// ─────────────────────────────────────────────

function calculateCost(usage: TokenUsage): AgentCost {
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

// ─────────────────────────────────────────────
// 9. LOGGER
// ─────────────────────────────────────────────

function logAgentResult(
    result: AgentResult,
    duration: number,
): void {
    const usage = getTokenUsage(result);
    const cost = calculateCost(usage);

    console.log("\n╔══════════ AGENT EXECUTION ══════════╗");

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

        if ("tool_calls" in message && message.tool_calls?.length) {
            for (const call of message.tool_calls) {
                console.log(`🔧 Tool: ${call.name}`);
                console.log("📦 Args:", call.args);
            }
        }

        // Token usage individual da mensagem, se disponível
        if ("usage_metadata" in message && message.usage_metadata) {
            console.log("📊 Token usage:", message.usage_metadata);
        }
    }

    console.log("\n╚══════════════════════════════════════╝\n");
}

// ─────────────────────────────────────────────
// 10. MAIN
// ─────────────────────────────────────────────

async function main(): Promise<void> {
    console.log("🚀 Starting LangChain Agent...\n");

    const startTime = Date.now();

    try {
        const inputs = ["What is 8 multiplied by 6?", "What is 7 multiplied by 9?"]

        const ask = (inputContent: string) =>
            agent.invoke(
                {
                    messages: [
                        {
                            role: "user",
                            content: inputContent,
                        },
                    ]
                },
                {
                    callbacks: [new DeepEvalCallbackHandler({
                        name: "math-agent",
                        tags: ["langchain", "math"],
                        metadata: {team: "support"},
                    })]
                },
            );

        // Goldens are the inputs you want to evaluate.
        const dataset = new EvaluationDataset({
            goldens: inputs.map(input => new Golden({input})),
        });

        // The `TaskCompletionMetric` is passed into the `evalsIterator`.
        for await (const golden of dataset.evalsIterator({
            metrics: [
                new TaskCompletionMetric(),
                new StepEfficiencyMetric(),
                new PlanAdherenceMetric(),
            ],
        })) {
            const result = await ask((golden as Golden).input);

            const duration = Date.now() - startTime;

            logAgentResult(result, duration);

            console.log("✅ Ask finished!");
        }

        console.log("✅ Agent completed successfully!");
    } catch (error: unknown) {
        const duration = Date.now() - startTime;

        console.error("\n❌ Agent execution failed");
        console.error(`⏱️ Time until failure: ${duration}ms`);

        if (error instanceof Error) {
            console.error("📝 Error:", error.message);
            console.error("📚 Stack:", error.stack);
        } else {
            console.error("Error details:", error);
        }
    }
}

// ─────────────────────────────────────────────
// 11. START
// ─────────────────────────────────────────────

main().catch(console.error);
