import "dotenv/config";
import {randomUUID} from "node:crypto";
import {initChatModel} from "langchain";

import {agent} from "../agent/agent.js";
import {ask} from "../agent/conversation.js";
import {MODEL_NAME} from "../config.js";
import {getAgentOutcome} from "../server/agent-review.js";
import {createRetrievalSources} from "../server/retrieval-sources.js";
import {formatMathAnswer, structuredMathAnswerSchema} from "./math-answer.js";

async function main() {
    const question = process.argv.slice(2).join(" ").trim();
    if (!question) throw new Error('Provide a question, e.g. npm run structured -- "What is 8 times 6?"');

    const sources = createRetrievalSources();
    const result = await ask(agent, question, randomUUID(), sources.callbacks);
    const outcome = getAgentOutcome(result);
    if (outcome.kind !== "answer") {
        throw new Error("The agent requested approval; use the web chat to review it.");
    }
    const model = await initChatModel(MODEL_NAME);
    const formatter = model.withStructuredOutput(structuredMathAnswerSchema, {name: "math_answer"});
    const answer = await formatMathAnswer(formatter, outcome.answer, sources.getSources());
    console.log(JSON.stringify({answer, sources: sources.getSources()}, null, 2));
}

main().catch(error => {
    console.error("Structured answer failed:", error instanceof Error ? error.message : "Unknown error");
    process.exitCode = 1;
});
