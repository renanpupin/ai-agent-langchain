import type {BaseChatModel} from "@langchain/core/language_models/chat_models";
import type {RunnableConfig} from "@langchain/core/runnables";
import type {ToolRuntime} from "@langchain/core/tools";
import {initChatModel, tool} from "langchain";
import * as z from "zod";

import {retrieveMathDocumentsByKeyword} from "../knowledge/retrieve-by-keyword.js";
import {createModelRagEvaluator, createModelRagReformulator, createRagWorkflow} from "../rag/index.js";
import type {RagWorkflowResult} from "../rag/types.js";

export const REVIEWED_RETRIEVAL_TOOL_NAME = "retrieve_math_with_review";

type Workflow = {run(query: string, config?: RunnableConfig): Promise<RagWorkflowResult>};

export function createReviewedRetrievalTool(getWorkflow: () => Promise<Workflow>) {
    return tool(async ({query}, runtime: ToolRuntime) => {
        const workflow = await getWorkflow();
        const result = await workflow.run(query, runtime.config);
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
        description: "Search the math references with a LangGraph workflow and model-based relevance assessment; it may reformulate once. A partial result is not sufficient evidence.",
        schema: z.object({query: z.string().trim().min(1).max(500).describe("The mathematical question to research.")}),
    });
}

export function createModelReviewedRetrievalTool(model: string | BaseChatModel) {
    let workflow: Promise<Workflow> | undefined;
    return createReviewedRetrievalTool(() => {
        if (!workflow) {
            workflow = Promise.resolve(typeof model === "string" ? initChatModel(model) : model)
                .then(chatModel => createRagWorkflow({
                    search: retrieveMathDocumentsByKeyword,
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
