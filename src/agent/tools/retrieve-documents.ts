import type {EmbeddingsInterface} from "@langchain/core/embeddings";
import {tool} from "langchain";
import * as z from "zod";
import {createDocumentRetriever} from "../knowledge/document-index.js";

export const DOCUMENT_RETRIEVAL_TOOL_NAME = "retrieve_documents";

export function createRetrieveDocumentsTool(embeddings: EmbeddingsInterface, databasePath: string, embeddingModelId: string | undefined) {
    const retrieve = embeddingModelId ? createDocumentRetriever(embeddings, databasePath, embeddingModelId) : undefined;
    return tool(async ({query}) => {
        if (!retrieve) throw new Error("A document index embedding model ID is required when using custom embeddings");
        const documents = await retrieve(query);
        return documents.length ? JSON.stringify(documents) : "No matching ingested documents found.";
    }, {
        name: DOCUMENT_RETRIEVAL_TOOL_NAME,
        description: "Search the explicitly ingested local documents by meaning. Results contain source file names and chunk numbers.",
        schema: z.object({query: z.string().trim().min(1).max(500).describe("The question or topic to find in the ingested documents.")}),
    });
}
