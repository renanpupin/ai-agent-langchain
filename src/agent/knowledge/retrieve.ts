import {MemoryVectorStore} from "@langchain/classic/vectorstores/memory";
import {Document} from "@langchain/core/documents";
import type {EmbeddingsInterface} from "@langchain/core/embeddings";

import {RETRIEVAL_MIN_SIMILARITY} from "../../config.js";
import {MATH_DOCUMENTS} from "./math-documents.js";

export type RetrievedMathDocument = {
    id: string;
    title: string;
    content: string;
};

export function createMathRetriever(embeddings: EmbeddingsInterface) {
    let index: Promise<MemoryVectorStore> | undefined;

    function getIndex(): Promise<MemoryVectorStore> {
        if (!index) {
            const documents = MATH_DOCUMENTS.map(document => new Document({
                id: document.id,
                pageContent: `${document.title}\n${document.content}`,
                metadata: {title: document.title},
            }));
            index = MemoryVectorStore.fromDocuments(documents, embeddings).catch(error => {
                index = undefined;
                throw error;
            });
        }
        return index;
    }

    return async (query: string): Promise<RetrievedMathDocument[]> => {
        const store = await getIndex();
        const results = await store.similaritySearchWithScore(query, 3);
        return results
            .filter(([, score]) => score >= RETRIEVAL_MIN_SIMILARITY)
            .map(([document]) => {
                if (!document.id || typeof document.metadata.title !== "string") {
                    throw new Error("Retrieved math document is missing its ID or title");
                }
                return {
                    id: document.id,
                    title: document.metadata.title,
                    content: document.pageContent,
                };
            });
    };
}
