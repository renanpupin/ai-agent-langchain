import type {BaseChatModel} from "@langchain/core/language_models/chat_models";
import {MemorySaver} from "@langchain/langgraph";
import {createAgent} from "langchain";

import {SYSTEM_PROMPT} from "./system-prompt.js";
import {multiplyTool} from "./tools/multiply.js";
import {retrieveMathKnowledgeTool} from "./tools/retrieve-math-knowledge.js";

export function createMathAgent(model: string | BaseChatModel) {
    return createAgent({
        model,
        tools: [multiplyTool, retrieveMathKnowledgeTool],
        systemPrompt: SYSTEM_PROMPT,
        checkpointer: new MemorySaver(),
    });
}

export type MathAgent = ReturnType<typeof createMathAgent>;
export type AgentResult = Awaited<ReturnType<MathAgent["invoke"]>>;
