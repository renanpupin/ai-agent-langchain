import type {BaseChatModel} from "@langchain/core/language_models/chat_models";
import type {EmbeddingsInterface} from "@langchain/core/embeddings";
import type {RunnableConfig} from "@langchain/core/runnables";
import type {ToolRuntime} from "@langchain/core/tools";
import {initChatModel, tool} from "langchain";
import * as z from "zod";

import {retrieveMathDocumentsByKeyword} from "../knowledge/retrieve-by-keyword.js";
import {createDocumentRetriever} from "../knowledge/document-index.js";
import {createModelRagEvaluator, createModelRagReformulator, createRagWorkflow} from "../rag/index.js";
import {createHumanReviewedRagRunner} from "../rag/human-review.js";
import type {RagSearch, RagWorkflowResult} from "../rag/types.js";

export const REVIEWED_RETRIEVAL_TOOL_NAME = "retrieve_math_with_review";

type Workflow = {run(query: string, config?: RunnableConfig): Promise<RagWorkflowResult>};

export function createReviewedRetrievalTool(getWorkflow: () => Promise<Workflow>) {
    const humanReviewedRun = createHumanReviewedRagRunner(async (query, config) => (await getWorkflow()).run(query, config));
    return tool(async ({query}, runtime: ToolRuntime) => {
        const {result} = await humanReviewedRun(query, runtime.toolCallId);
        console.info(JSON.stringify({
            event: "rag.workflow_finished",
            status: result.status,
            stopReason: result.stopReason,
            searches: result.searches,
            steps: result.trace.map(entry => entry.step),
        }));
        return JSON.stringify({
            status: result.status,
            documents: result.documents,
            searches: result.searches,
        });
    }, {
        name: REVIEWED_RETRIEVAL_TOOL_NAME,
        description: "Search ingested documents when available, otherwise fall back to math references by keyword, with LangGraph model-based relevance assessment; it may reformulate once. A partial result is not sufficient evidence.",
        schema: z.object({query: z.string().trim().min(1).max(500).describe("The mathematical question to research.")}),
    });
}

export function createReviewedDocumentSearch(documentSearch?: RagSearch): RagSearch {
    if (!documentSearch) return retrieveMathDocumentsByKeyword;
    return async (query, config) => {
        const documents = await documentSearch(query, config);
        return documents.length ? documents : retrieveMathDocumentsByKeyword(query);
    };
}

export function createModelReviewedRetrievalTool(
    model: string | BaseChatModel,
    documents?: {embeddings: EmbeddingsInterface; databasePath: string; embeddingModelId: string},
) {
    let workflow: Promise<Workflow> | undefined;
    const search = createReviewedDocumentSearch(documents && createDocumentRetriever(
        documents.embeddings, documents.databasePath, documents.embeddingModelId,
    ));
    return createReviewedRetrievalTool(() => {
        if (!workflow) {
            workflow = Promise.resolve(typeof model === "string" ? initChatModel(model) : model)
                .then(chatModel => createRagWorkflow({
                    search,
                    evaluate: createModelRagEvaluator(chatModel),
                    reformulate: createModelRagReformulator(chatModel),
                }))
                .catch(error => {
                    workflow = undefined;
                    throw error;
                });
        }
        return workflow;
    });
}
