import {BaseCallbackHandler} from "@langchain/core/callbacks/base";
import {isToolMessage} from "@langchain/core/messages";
import type {Serialized} from "@langchain/core/load/serializable";
import * as z from "zod";
import {REVIEWED_RETRIEVAL_TOOL_NAME} from "../agent/tools/retrieve-math-with-review.js";
import {DOCUMENT_RETRIEVAL_TOOL_NAME} from "../agent/tools/retrieve-documents.js";

export type RetrievalSource = {id: string; title: string};

const retrievalTools = new Set([
    "retrieve_math_knowledge", "retrieve_math_semantically", "retrieve_math_from_lancedb", "retrieve_math_agentically", REVIEWED_RETRIEVAL_TOOL_NAME, DOCUMENT_RETRIEVAL_TOOL_NAME,
]);
const documentsSchema = z.array(z.object({
    id: z.string().min(1),
    title: z.string().min(1),
    content: z.string(),
}));

export function createRetrievalSources() {
    const runs = new Map<string, string>();
    const sources = new Map<string, RetrievalSource>();

    class RetrievalCallbacks extends BaseCallbackHandler {
        name = "retrieval-sources";

        constructor() {
            super({_awaitHandler: true});
        }

        override handleToolStart(tool: Serialized, _input: string, runId: string, _parent?: string, _tags?: string[], _metadata?: Record<string, unknown>, runName?: string) {
            const name = runName ?? tool.id.at(-1) ?? "";
            if (retrievalTools.has(name)) runs.set(runId, name);
        }

        override handleToolEnd(output: unknown, runId: string) {
            const name = runs.get(runId);
            if (!name) return;
            runs.delete(runId);
            if (isToolMessage(output) && output.status === "error") return;
            const content = isToolMessage(output) ? output.content : output;
            if (content === "No matching math reference documents found." || content === "No matching ingested documents found.") return;
            if (typeof content !== "string") {
                console.error(JSON.stringify({event: "retrieval.sources_invalid"}));
                return;
            }
            try {
                const decoded: unknown = JSON.parse(content);
                const reviewed = z.object({
                    status: z.enum(["sufficient", "partial", "not_found"]),
                    documents: documentsSchema,
                    searches: z.number().int().min(1),
                }).strict();
                const parsed = name === REVIEWED_RETRIEVAL_TOOL_NAME
                    ? reviewed.safeParse(decoded) : documentsSchema.safeParse(decoded);
                const documents = parsed.success
                    ? (Array.isArray(parsed.data) ? parsed.data : parsed.data.documents)
                    : undefined;
                if (!documents) {
                    console.error(JSON.stringify({event: "retrieval.sources_invalid"}));
                    return;
                }
                for (const {id, title} of documents) {
                    if (!sources.has(id)) sources.set(id, {id, title});
                }
            } catch {
                console.error(JSON.stringify({event: "retrieval.sources_invalid"}));
            }
        }

        override handleToolError(_error: unknown, runId: string) {
            runs.delete(runId);
        }
    }

    return {callbacks: [new RetrievalCallbacks()], getSources: () => [...sources.values()]};
}
