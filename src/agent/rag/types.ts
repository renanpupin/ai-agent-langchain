import type {RunnableConfig} from "@langchain/core/runnables";
import {z} from "zod";

export type RagDocument = {
    id: string;
    content: string;
    title?: string;
    /** Origin of the document (URL, file, ...). Reported only when the document is returned. */
    source?: string;
    /** One-based chunk number for ingested documents, when available. */
    chunk?: number;
};

export type RagSearch = (query: string, config?: RunnableConfig) => Promise<RagDocument[]> | RagDocument[];

export const documentAssessmentSchema = z.object({
    id: z.string().min(1),
    relevant: z.boolean(),
    reason: z.string().optional(),
}).strict();

export const ragEvaluationSchema = z.object({
    assessments: z.array(documentAssessmentSchema),
    /** True when the relevant documents gathered so far are enough to answer the question. */
    sufficient: z.boolean(),
    /** What is missing or what to change in the next query. */
    feedback: z.string().optional(),
}).strict();

export const ragModelEvaluationSchema = z.object({
    assessments: z.array(z.object({
        id: z.string().min(1),
        relevant: z.boolean(),
        reason: z.string().nullable(),
    }).strict()),
    sufficient: z.boolean(),
    feedback: z.string().nullable(),
}).strict();

export type RagEvaluation = z.infer<typeof ragEvaluationSchema>;

export type RagEvaluatorInput = {
    question: string;
    query: string;
    attempt: number;
    /** Documents returned by the latest search that were not evaluated before. */
    documents: RagDocument[];
    /** Documents already accepted in previous attempts. */
    acceptedDocuments: RagDocument[];
};

/** May return any value: the workflow validates it with {@link ragEvaluationSchema}. */
export type RagEvaluator = (input: RagEvaluatorInput, config?: RunnableConfig) => Promise<unknown> | unknown;

export type RagReformulatorInput = {
    question: string;
    previousQueries: string[];
    evaluation: RagEvaluation;
    acceptedDocuments: RagDocument[];
};

export type RagReformulator = (input: RagReformulatorInput, config?: RunnableConfig) => Promise<string> | string;

export type RagStep = "search" | "evaluate" | "reformulate" | "finish";

export type RagTraceEntry = {
    step: RagStep;
    attempt: number;
    query?: string;
    detail: string;
};

export type RagStatus =
    /** Relevant documents were found and judged sufficient. */
    | "sufficient"
    /** Some relevant documents were found but the search stopped before they were judged sufficient. */
    | "partial"
    /** No relevant document was found. */
    | "not_found";

export type RagStopReason = "sufficient" | "max_searches" | "no_new_query" | "no_new_documents" | "truncated";

export type RagWorkflowResult = {
    status: RagStatus;
    stopReason: RagStopReason;
    question: string;
    /** Only documents judged relevant; never irrelevant ones. */
    documents: RagDocument[];
    /** Distinct sources of the returned documents only. */
    sources: string[];
    queries: string[];
    searches: number;
    trace: RagTraceEntry[];
};

export type RagWorkflowOptions = {
    /** Maximum number of searches, including the first. Default 2, hard cap 2. */
    maxSearches?: number;
    maxQueryLength?: number;
    /** Documents kept from each search. */
    maxDocumentsPerSearch?: number;
    /** Documents returned at the end. */
    maxReturnedDocuments?: number;
};

export type RagWorkflowDeps = {
    search: RagSearch;
    evaluate: RagEvaluator;
    reformulate: RagReformulator;
};

export class RagWorkflowError extends Error {
    constructor(
        readonly step: RagStep | "input",
        message: string,
        options?: {cause?: unknown},
    ) {
        super(`RAG workflow failed at "${step}": ${message}`, options);
        this.name = "RagWorkflowError";
    }
}
