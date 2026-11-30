import {createHash} from "node:crypto";
import {connect, type Table} from "@lancedb/lancedb";
import type {EmbeddingsInterface} from "@langchain/core/embeddings";
import * as z from "zod";

import {RETRIEVAL_MIN_SIMILARITY} from "../../config.js";
import {MATH_DOCUMENTS} from "./math-documents.js";
import type {RetrievedMathDocument} from "./retrieve.js";

const rowSchema = z.object({
    id: z.string(),
    title: z.string(),
    content: z.string(),
    _distance: z.number().finite(),
});

export function createLanceMathRetriever(
    embeddings: EmbeddingsInterface,
    databasePath: string,
    embeddingModelId: string,
) {
    if (!embeddingModelId.trim()) {
        throw new Error("A LanceDB embedding model ID is required");
    }
    const documents = MATH_DOCUMENTS.map(({id, title, content}) => ({
        id,
        title,
        content: `${title}\n${content}`,
    }));
    const fingerprint = createHash("sha256")
        .update(JSON.stringify({embeddingModelId, documents}))
        .digest("hex");
    const tableName = `math_${fingerprint}`;
    let index: Promise<Table> | undefined;

    function getIndex(): Promise<Table> {
        if (!index) {
            index = (async () => {
                const db = await connect(databasePath);
                if ((await db.tableNames()).includes(tableName)) {
                    return db.openTable(tableName);
                }
                const vectors = await embeddings.embedDocuments(documents.map(document => document.content));
                if (vectors.length !== documents.length) {
                    throw new Error("Embedding count does not match document count");
                }
                const rows = documents.map((document, i) => ({...document, vector: vectors[i]}));
                return db.createTable(tableName, rows, {mode: "exist_ok"});
            })().catch(error => {
                index = undefined;
                throw error;
            });
        }
        return index;
    }

    return async (query: string): Promise<RetrievedMathDocument[]> => {
        const table = await getIndex();
        const vector = await embeddings.embedQuery(query);
        const results = await table.vectorSearch(vector).distanceType("cosine").limit(3).toArray();
        return results
            .map(row => rowSchema.parse(row))
            .filter(row => 1 - row._distance >= RETRIEVAL_MIN_SIMILARITY)
            .map(({id, title, content}) => ({id, title, content}));
    };
}
