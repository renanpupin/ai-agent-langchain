import {getConfig, interrupt, task} from "@langchain/langgraph";
import * as z from "zod";
import type {RunnableConfig} from "@langchain/core/runnables";

import type {RagWorkflowResult} from "./types.js";

export const RAG_REVIEW_KIND = "rag_evidence_review";

export const ragReviewDecisionSchema = z.object({
    type: z.enum(["approve", "reject"]),
}).strict();

export const ragReviewInterruptSchema = z.object({
    kind: z.literal(RAG_REVIEW_KIND),
    toolCallId: z.string().min(1),
    status: z.enum(["partial", "not_found"]),
    documents: z.array(z.object({
        id: z.string().min(1),
        title: z.string().optional(),
        content: z.string(),
        source: z.string().optional(),
        chunk: z.number().int().positive().optional(),
    }).strict()),
}).strict();

export type RagReviewInterrupt = z.infer<typeof ragReviewInterruptSchema>;
export type RagReviewDecision = z.infer<typeof ragReviewDecisionSchema>["type"];

/**
 * Wrap a reviewed retrieval in a checkpointed task before interrupting.
 * The task prevents repeating retrieval when the interrupted node resumes.
 * Call only from a checkpointed LangGraph node or tool.
 */
export function createHumanReviewedRagRunner(
    run: (query: string, config?: RunnableConfig) => Promise<RagWorkflowResult>,
) {
    const retrieve = task("retrieve_for_human_review", async (query: string) => run(query, getConfig()));

    return async (query: string, toolCallId: string): Promise<{
        result: RagWorkflowResult;
        decision?: RagReviewDecision;
    }> => {
        const result = await retrieve(query);
        if (result.status === "sufficient") return {result};

        const payload = ragReviewInterruptSchema.parse({
            kind: RAG_REVIEW_KIND,
            toolCallId,
            status: result.status,
            documents: result.documents.map(({id, title, content, source, chunk}) => ({
                id, content,
                ...(title === undefined ? {} : {title}),
                ...(source === undefined ? {} : {source}),
                ...(chunk === undefined ? {} : {chunk}),
            })),
        });
        const decision = ragReviewDecisionSchema.parse(interrupt(payload)).type;
        if (decision === "reject") {
            return {result: {...result, documents: [], sources: []}, decision};
        }
        return {result, decision};
    };
}
