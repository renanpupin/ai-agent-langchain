import {createAgent, initChatModel} from "langchain";
import {MemorySaver} from "@langchain/langgraph";
import {MODEL_MAX_TOKENS, MODEL_NAME, MODEL_TEMPERATURE, MODEL_TIMEOUT} from "../config.js";
import {multiplyTool} from "./tools/multiply.js";

const model = await initChatModel(MODEL_NAME, {
    temperature: MODEL_TEMPERATURE,
    timeout: MODEL_TIMEOUT,
    maxTokens: MODEL_MAX_TOKENS,
});

export const agent = createAgent({
    model: MODEL_NAME,
    tools: [multiplyTool],
    systemPrompt: "Be concise.",
    checkpointer: new MemorySaver(),
});

export type AgentResult = Awaited<ReturnType<typeof agent.invoke>>;
