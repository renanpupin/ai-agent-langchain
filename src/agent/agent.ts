import {initChatModel} from "langchain";
import {MODEL_MAX_TOKENS, MODEL_NAME, MODEL_TEMPERATURE, MODEL_TIMEOUT} from "../config.js";
import {createMathAgent} from "./create-agent.js";

const model = await initChatModel(MODEL_NAME, {
    temperature: MODEL_TEMPERATURE,
    timeout: MODEL_TIMEOUT,
    maxTokens: MODEL_MAX_TOKENS,
});

export const agent = createMathAgent(MODEL_NAME);

export type {AgentResult} from "./create-agent.js";
