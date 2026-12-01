import {BaseCallbackHandler} from "@langchain/core/callbacks/base";
import {isToolMessage} from "@langchain/core/messages";
import type {Serialized} from "@langchain/core/load/serializable";
import * as z from "zod";

export type RetrievalSource = {id: string; title: string};

const retrievalTools = new Set([
    "retrieve_math_knowledge", "retrieve_math_semantically", "retrieve_math_from_lancedb", "retrieve_math_agentically",
]);
const documentsSchema = z.array(z.object({
    id: z.string().min(1),
    title: z.string().min(1),
    content: z.string(),
}));

export function createRetrievalSources() {
    const runs = new Set<string>();
    const sources = new Map<string, RetrievalSource>();

    class RetrievalCallbacks extends BaseCallbackHandler {
        name = "retrieval-sources";

        constructor() {
            super({_awaitHandler: true});
        }

        override handleToolStart(tool: Serialized, _input: string, runId: string, _parent?: string, _tags?: string[], _metadata?: Record<string, unknown>, runName?: string) {
            if (retrievalTools.has(runName ?? tool.id.at(-1) ?? "")) runs.add(runId);
        }

        override handleToolEnd(output: unknown, runId: string) {
            if (!runs.delete(runId)) return;
            if (isToolMessage(output) && output.status === "error") return;
            const content = isToolMessage(output) ? output.content : output;
            if (content === "No matching math reference documents found.") return;
            if (typeof content !== "string") {
                console.error(JSON.stringify({event: "retrieval.sources_invalid"}));
                return;
            }
            try {
                const documents = documentsSchema.safeParse(JSON.parse(content));
                if (!documents.success) {
                    console.error(JSON.stringify({event: "retrieval.sources_invalid"}));
                    return;
                }
                for (const {id, title} of documents.data) {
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
