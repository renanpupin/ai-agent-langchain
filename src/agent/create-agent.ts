import type {BaseChatModel} from "@langchain/core/language_models/chat_models";
import {MemorySaver} from "@langchain/langgraph";
import {createAgent} from "langchain";

import {multiplyTool} from "./tools/multiply.js";

export function createMathAgent(model: string | BaseChatModel) {
    return createAgent({
        model,
        tools: [multiplyTool],
        systemPrompt: "Be concise.",
        checkpointer: new MemorySaver(),
    });
}

export type MathAgent = ReturnType<typeof createMathAgent>;
export type AgentResult = Awaited<ReturnType<MathAgent["invoke"]>>;
