import type {BaseChatModel} from "@langchain/core/language_models/chat_models";
import type {EmbeddingsInterface} from "@langchain/core/embeddings";
import {MemorySaver} from "@langchain/langgraph";
import {OpenAIEmbeddings} from "@langchain/openai";
import {createAgent, humanInTheLoopMiddleware} from "langchain";

import {EMBEDDING_MODEL, LANCEDB_PATH} from "../config.js";
import {SYSTEM_PROMPT} from "./system-prompt.js";
import {multiplyTool} from "./tools/multiply.js";
import {createSaveAnnotationTool} from "./tools/save-annotation.js";
import {annotationStore, type AnnotationStore} from "./annotations/store.js";
import {createGuardrails} from "./guardrails.js";
import {createContextWindow} from "./context-window.js";
import {retrieveMathKnowledgeTool} from "./tools/retrieve-math-knowledge.js";
import {retrieveMathAgenticallyTool} from "./tools/retrieve-math-agentically.js";
import {createModelReviewedRetrievalTool} from "./tools/retrieve-math-with-review.js";
import {createRetrieveMathSemanticallyTool} from "./tools/retrieve-math-semantically.js";
import {createRetrieveMathFromLanceDBTool} from "./tools/retrieve-math-from-lancedb.js";
import {createRetrieveDocumentsTool} from "./tools/retrieve-documents.js";

const AGENT_RECURSION_LIMIT = 100;

export function createMathAgent(
    model: string | BaseChatModel,
    embeddings?: EmbeddingsInterface,
    lanceDb?: {path: string; embeddingModelId: string},
    annotations: AnnotationStore = annotationStore,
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
            createSaveAnnotationTool(annotations),
            retrieveMathKnowledgeTool,
            retrieveMathAgenticallyTool,
            createModelReviewedRetrievalTool(model, lanceOptions.embeddingModelId ? {
                embeddings: embeddingProvider,
                databasePath: lanceOptions.path,
                embeddingModelId: lanceOptions.embeddingModelId,
            } : undefined),
            createRetrieveMathSemanticallyTool(embeddingProvider),
            createRetrieveMathFromLanceDBTool(embeddingProvider, lanceOptions.path, lanceOptions.embeddingModelId),
            createRetrieveDocumentsTool(embeddingProvider, lanceOptions.path, lanceOptions.embeddingModelId),
        ],
        systemPrompt: SYSTEM_PROMPT,
        middleware: [
            ...createGuardrails(),
            createContextWindow(),
            humanInTheLoopMiddleware({
                interruptMode: "per_call",
                interruptOn: {
                    save_annotation: {
                        allowedDecisions: ["approve", "reject"],
                        description: "Review this annotation before saving it.",
                    },
                },
            }),
        ],
        checkpointer: new MemorySaver(),
    }).withConfig({recursionLimit: AGENT_RECURSION_LIMIT});
}

export type MathAgent = ReturnType<typeof createMathAgent>;
export type AgentResult = Awaited<ReturnType<MathAgent["invoke"]>>;
