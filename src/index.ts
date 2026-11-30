import "dotenv/config";

import {randomUUID} from "node:crypto";
import {agent} from "./agent/agent.js";
import {ask} from "./agent/conversation.js";
import {logAgentResult} from "./reporting/logger.js";

async function main(): Promise<void> {
    console.log("🚀 Starting LangChain Agent...\n");

    const startTime = Date.now();
    const threadId = randomUUID();

    try {
        for (const input of [
            "What is 8 multiplied by 6?",
            "Multiply that result by 2.",
            "Use keyword search to explain the distributive property of multiplication.",
            "Use semantic search to explain why reversing the order of factors doesn't change the product.",
            "Use the persistent local LanceDB database to explain how regrouping factors affects their product.",
        ]) {
            const result = await ask(agent, input, threadId);
            logAgentResult(result, Date.now() - startTime);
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
        process.exitCode = 1;
    }
}

main().catch(console.error);
