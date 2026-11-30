import "dotenv/config";

import {runEvaluation} from "./evaluation/evaluate.js";

async function main(): Promise<void> {
    console.log("🚀 Starting LangChain Agent...\n");

    const startTime = Date.now();

    try {
        await runEvaluation(startTime);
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

main().catch(console.error);
