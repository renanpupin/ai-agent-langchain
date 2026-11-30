import type {BaseChatModel} from "@langchain/core/language_models/chat_models";
import type {EmbeddingsInterface} from "@langchain/core/embeddings";
import {MemorySaver} from "@langchain/langgraph";
import {OpenAIEmbeddings} from "@langchain/openai";
import {createAgent} from "langchain";

import {EMBEDDING_MODEL, LANCEDB_PATH} from "../config.js";
import {SYSTEM_PROMPT} from "./system-prompt.js";
import {multiplyTool} from "./tools/multiply.js";
import {retrieveMathKnowledgeTool} from "./tools/retrieve-math-knowledge.js";
import {createRetrieveMathSemanticallyTool} from "./tools/retrieve-math-semantically.js";
import {createRetrieveMathFromLanceDBTool} from "./tools/retrieve-math-from-lancedb.js";

export function createMathAgent(
    model: string | BaseChatModel,
    embeddings?: EmbeddingsInterface,
    lanceDb?: {path: string; embeddingModelId: string},
) {
    const embeddingProvider = embeddings ?? new OpenAIEmbeddings({model: EMBEDDING_MODEL});
    const lanceOptions = lanceDb ?? {
        path: LANCEDB_PATH,
        embeddingModelId: embeddings ? undefined : EMBEDDING_MODEL,
    };
    return createAgent({
        model,
        tools: [
            multiplyTool,
            retrieveMathKnowledgeTool,
            createRetrieveMathSemanticallyTool(embeddingProvider),
            createRetrieveMathFromLanceDBTool(embeddingProvider, lanceOptions.path, lanceOptions.embeddingModelId),
        ],
        systemPrompt: SYSTEM_PROMPT,
        checkpointer: new MemorySaver(),
    });
}

export type MathAgent = ReturnType<typeof createMathAgent>;
export type AgentResult = Awaited<ReturnType<MathAgent["invoke"]>>;
