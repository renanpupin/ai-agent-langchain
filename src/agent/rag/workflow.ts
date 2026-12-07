import type {RunnableConfig} from "@langchain/core/runnables";
import {CallbackManager} from "@langchain/core/callbacks/manager";
import {dispatchCustomEvent} from "@langchain/core/callbacks/dispatch";
import {Annotation, END, START, StateGraph} from "@langchain/langgraph";

import {RAG_STEP_EVENT} from "../../reporting/rag-events.js";
import {createRunMetrics} from "../../reporting/run-metrics.js";
import {isolateConfig} from "./config.js";
import {
    RagWorkflowError,
    ragEvaluationSchema,
    type RagDocument,
    type RagEvaluation,
    type RagStopReason,
    type RagTraceEntry,
    type RagWorkflowDeps,
    type RagWorkflowOptions,
    type RagWorkflowResult,
} from "./types.js";

export const MAX_RAG_SEARCHES = 2;
const DEFAULTS = {maxQueryLength: 500, maxDocumentsPerSearch: 5, maxReturnedDocuments: 3};

const State = Annotation.Root({
    question: Annotation<string>(),
    query: Annotation<string>(),
    queries: Annotation<string[]>({reducer: (a, b) => [...a, ...b], default: () => []}),
    attempt: Annotation<number>({reducer: (_, b) => b, default: () => 0}),
    /** Documents from the latest search not evaluated yet. */
    pending: Annotation<RagDocument[]>({reducer: (_, b) => b, default: () => []}),
    seenIds: Annotation<string[]>({reducer: (a, b) => [...a, ...b], default: () => []}),
    accepted: Annotation<RagDocument[]>({reducer: (a, b) => [...a, ...b], default: () => []}),
    evaluation: Annotation<RagEvaluation | undefined>({reducer: (_, b) => b, default: () => undefined}),
    stopReason: Annotation<RagStopReason | undefined>({reducer: (_, b) => b, default: () => undefined}),
    trace: Annotation<RagTraceEntry[]>({reducer: (a, b) => [...a, ...b], default: () => []}),
});

type RagState = typeof State.State;

function observedNode<T>(
    step: "search" | "evaluate" | "reformulate",
    run: (state: RagState, config?: RunnableConfig) => Promise<T>,
) {
    return async (state: RagState, config?: RunnableConfig): Promise<T> => {
        const metrics = createRunMetrics();
        const callbacks = CallbackManager.configure(config?.callbacks)?.copy(metrics.callbacks, true)
            ?? CallbackManager.configure(metrics.callbacks);
        let outcome: "completed" | "failed" = "completed";
        try {
            return await run(state, {...config, callbacks});
        } catch (error) {
            outcome = "failed";
            throw error;
        } finally {
            const {durationMs, modelCalls, measuredModelCalls, estimatedCostUsd} = metrics.getMetrics();
            try {
                await dispatchCustomEvent(RAG_STEP_EVENT, {
                    step, attempt: step === "search" ? state.attempt + 1 : state.attempt,
                    outcome, durationMs, modelCalls, measuredModelCalls, estimatedCostUsd,
                }, config);
            } catch {
                console.warn(JSON.stringify({event: "rag.step_event_dispatch_failed", step}));
            }
        }
    };
}

function normalizeQuery(value: unknown, maxLength: number, step: "input" | "reformulate"): string {
    if (typeof value !== "string") throw new RagWorkflowError(step, "query must be a string");
    const query = value.replace(/\s+/g, " ").trim();
    if (!query) throw new RagWorkflowError(step, "query is empty");
    if (query.length > maxLength) throw new RagWorkflowError(step, `query exceeds ${maxLength} characters`);
    return query;
}

function positiveInt(name: string, value: number | undefined, fallback: number, max = Infinity): number {
    const resolved = value ?? fallback;
    if (!Number.isInteger(resolved) || resolved < 1 || resolved > max) {
        throw new RagWorkflowError("input", `${name} must be an integer between 1 and ${max}`);
    }
    return resolved;
}

async function guard<T>(step: "search" | "evaluate" | "reformulate", run: () => Promise<T> | T): Promise<T> {
    try {
        return await run();
    } catch (error) {
        if (error instanceof RagWorkflowError) throw error;
        throw new RagWorkflowError(step, error instanceof Error ? error.message : String(error), {cause: error});
    }
}

function sanitizeDocuments(value: unknown, limit: number): RagDocument[] {
    if (!Array.isArray(value)) throw new RagWorkflowError("search", "search must return an array");
    const seen = new Set<string>();
    const documents: RagDocument[] = [];
    for (const item of value) {
        const doc = item as Partial<RagDocument> | null;
        if (!doc || typeof doc.id !== "string" || !doc.id.trim() || typeof doc.content !== "string") {
            throw new RagWorkflowError("search", "search returned a document without a valid id/content");
        }
        if (seen.has(doc.id)) continue;
        seen.add(doc.id);
        documents.push({...doc, id: doc.id, content: doc.content} as RagDocument);
    }
    return documents.slice(0, limit);
}

/** Checks that the evaluation covers exactly the documents that were submitted. */
function validateEvaluation(raw: unknown, documents: RagDocument[]): RagEvaluation {
    const parsed = ragEvaluationSchema.safeParse(raw);
    if (!parsed.success) {
        throw new RagWorkflowError("evaluate", `malformed evaluation: ${parsed.error.message}`, {cause: parsed.error});
    }
    const expected = new Set(documents.map(document => document.id));
    const assessed = new Set<string>();
    for (const {id} of parsed.data.assessments) {
        if (!expected.has(id)) throw new RagWorkflowError("evaluate", `evaluation references unknown document "${id}"`);
        if (assessed.has(id)) throw new RagWorkflowError("evaluate", `evaluation repeats document "${id}"`);
        assessed.add(id);
    }
    for (const id of expected) {
        if (!assessed.has(id)) throw new RagWorkflowError("evaluate", `evaluation is missing document "${id}"`);
    }
    return parsed.data;
}

export function createRagWorkflow(deps: RagWorkflowDeps, options: RagWorkflowOptions = {}) {
    const maxSearches = positiveInt("maxSearches", options.maxSearches, MAX_RAG_SEARCHES, MAX_RAG_SEARCHES);
    const maxQueryLength = positiveInt("maxQueryLength", options.maxQueryLength, DEFAULTS.maxQueryLength);
    const maxPerSearch = positiveInt("maxDocumentsPerSearch", options.maxDocumentsPerSearch, DEFAULTS.maxDocumentsPerSearch);
    const maxReturned = positiveInt("maxReturnedDocuments", options.maxReturnedDocuments, DEFAULTS.maxReturnedDocuments);

    const graph = new StateGraph(State)
        .addNode("search", observedNode("search", async (state: RagState, config?: RunnableConfig) => {
            const attempt = state.attempt + 1;
            const found = await guard("search", () => deps.search(state.query, isolateConfig(config)));
            const documents = sanitizeDocuments(found, maxPerSearch);
            const seen = new Set(state.seenIds);
            const fresh = documents.filter(document => !seen.has(document.id));
            return {
                attempt,
                queries: [state.query],
                pending: fresh,
                seenIds: fresh.map(document => document.id),
                trace: [{
                    step: "search" as const, attempt, query: state.query,
                    detail: `${documents.length} documents, ${fresh.length} new`,
                }],
            };
        }))
        .addNode("evaluate", observedNode("evaluate", async (state: RagState, config?: RunnableConfig) => {
            if (!state.pending.length) {
                const evaluation: RagEvaluation = {assessments: [], sufficient: false, feedback: "The search returned no new documents."};
                return {
                    evaluation,
                    ...(state.attempt > 1 ? {stopReason: "no_new_documents" as const} : {}),
                    trace: [{step: "evaluate" as const, attempt: state.attempt, query: state.query, detail: "no new documents to evaluate"}],
                };
            }
            const raw = await guard("evaluate", () => deps.evaluate({
                question: state.question,
                query: state.query,
                attempt: state.attempt,
                documents: state.pending,
                acceptedDocuments: state.accepted,
            }, isolateConfig(config)));
            const evaluation = validateEvaluation(raw, state.pending);
            const relevantIds = new Set(evaluation.assessments.filter(a => a.relevant).map(a => a.id));
            const accepted = state.pending.filter(document => relevantIds.has(document.id));
            const total = state.accepted.length + accepted.length;
            // A model claiming sufficiency without any relevant document is not trusted.
            const sufficient = evaluation.sufficient && total > 0;
            return {
                accepted,
                evaluation: {...evaluation, sufficient},
                ...(sufficient ? {stopReason: "sufficient" as const} : {}),
                trace: [{
                    step: "evaluate" as const, attempt: state.attempt, query: state.query,
                    detail: `${accepted.length}/${state.pending.length} relevant, sufficient=${sufficient}`,
                }],
            };
        }))
        .addNode("reformulate", observedNode("reformulate", async (state: RagState, config?: RunnableConfig) => {
            const raw = await guard("reformulate", () => deps.reformulate({
                question: state.question,
                previousQueries: state.queries,
                evaluation: state.evaluation!,
                acceptedDocuments: state.accepted,
            }, isolateConfig(config)));
            const query = normalizeQuery(raw, maxQueryLength, "reformulate");
            if (state.queries.some(previous => previous.toLowerCase() === query.toLowerCase())) {
                return {
                    stopReason: "no_new_query" as const,
                    trace: [{step: "reformulate" as const, attempt: state.attempt, query, detail: "query already used"}],
                };
            }
            return {
                query,
                trace: [{step: "reformulate" as const, attempt: state.attempt, query, detail: "new query"}],
            };
        }))
        .addNode("finish", (state: RagState) => {
            const stopReason = state.stopReason ?? "max_searches";
            return {
                stopReason,
                trace: [{step: "finish" as const, attempt: state.attempt, detail: `stop: ${stopReason}`}],
            };
        })
        .addEdge(START, "search")
        .addEdge("search", "evaluate")
        .addConditionalEdges("evaluate", (state: RagState) => {
            if (state.stopReason) return "finish";
            return state.attempt >= maxSearches ? "finish" : "reformulate";
        }, ["reformulate", "finish"])
        .addConditionalEdges("reformulate", (state: RagState) => state.stopReason ? "finish" : "search", ["search", "finish"])
        .addEdge("finish", END)
        .compile();

    return {
        async run(question: string, config?: RunnableConfig): Promise<RagWorkflowResult> {
            const normalized = normalizeQuery(question, maxQueryLength, "input");
            const state = await graph.invoke({question: normalized, query: normalized}, isolateConfig(config));
            const documents = state.accepted.slice(0, maxReturned);
            const stopReason = state.stopReason === "sufficient" && state.accepted.length > maxReturned
                ? "truncated" : state.stopReason ?? "max_searches";
            const status = !state.accepted.length ? "not_found"
                : stopReason === "sufficient" ? "sufficient" : "partial";
            const sources = [...new Set(documents.flatMap(document => document.source ? [document.source] : []))];
            return {
                status, stopReason, question: normalized, documents, sources,
                queries: state.queries, searches: state.attempt, trace: state.trace,
            };
        },
    };
}
