import {createHash, randomUUID} from "node:crypto";
import {mkdir, readFile, rename, rm, writeFile} from "node:fs/promises";
import {join} from "node:path";
import {connect} from "@lancedb/lancedb";
import type {EmbeddingsInterface} from "@langchain/core/embeddings";
import * as z from "zod";
import {RETRIEVAL_MIN_SIMILARITY} from "../../config.js";
import {loadDocumentChunks} from "./document-ingestion.js";
import {DocumentIndexError, documentStage} from "./document-errors.js";

const manifestName = "document-index.json";
const manifestSchema = z.object({
    version: z.literal(1),
    embeddingModelId: z.string().min(1),
    table: z.string().regex(/^documents_[a-f0-9]{64}$/).nullable(),
    count: z.number().int().nonnegative(),
}).strict();
const resultSchema = z.object({
    id: z.string(), title: z.string(), content: z.string(), source: z.string(),
    chunk: z.number().int().positive(), _distance: z.number().finite(),
});

function assertModelId(id: string): void {
    if (!id.trim()) throw new Error("A document index embedding model ID is required");
}

function validateVectors(vectors: number[][], expected: number): void {
    if (vectors.length !== expected || !vectors.length) throw new Error("Embedding count does not match document count");
    const dimension = vectors[0].length;
    if (!dimension || vectors.some(vector => vector.length !== dimension ||
        vector.some(value => !Number.isFinite(value)) || !vector.some(value => value !== 0))) {
        throw new Error("Invalid document embeddings");
    }
}

export async function indexDocuments(directory: string, databasePath: string, embeddings: EmbeddingsInterface, embeddingModelId: string) {
    assertModelId(embeddingModelId);
    const chunks = await documentStage("load_documents", () => loadDocumentChunks(directory));
    const fingerprint = createHash("sha256").update(JSON.stringify({version: 1, embeddingModelId, chunks})).digest("hex");
    const tableName = chunks.length ? `documents_${fingerprint}` : null;
    await documentStage("prepare_index", () => mkdir(databasePath, {recursive: true}));
    if (tableName) {
        const db = await documentStage("open_index", () => connect(databasePath));
        if (!(await documentStage("open_index", () => db.tableNames())).includes(tableName)) {
            const vectors: number[][] = [];
            for (let offset = 0; offset < chunks.length; offset += 64) {
                const batch = chunks.slice(offset, offset + 64);
                const embedded = await documentStage("embed_documents", async () => {
                    const result = await embeddings.embedDocuments(batch.map(chunk => chunk.content));
                    validateVectors(result, batch.length);
                    return result;
                });
                vectors.push(...embedded);
            }
            await documentStage("embed_documents", async () => validateVectors(vectors, chunks.length));
            await documentStage("write_index", () => db.createTable(tableName, chunks.map((chunk, index) => ({...chunk, vector: vectors[index]})), {mode: "exist_ok"}));
        }
    }
    const manifest = {version: 1 as const, embeddingModelId, table: tableName, count: chunks.length};
    const temporary = join(databasePath, `.document-index-${randomUUID()}.json`);
    await documentStage("publish_index", async () => {
        try {
            await writeFile(temporary, JSON.stringify(manifest), {flag: "wx"});
            await rename(temporary, join(databasePath, manifestName));
        } finally {
            await rm(temporary, {force: true});
        }
    });
    return {chunks: chunks.length};
}

export function createDocumentRetriever(embeddings: EmbeddingsInterface, databasePath: string, embeddingModelId: string) {
    assertModelId(embeddingModelId);
    return async (query: string) => {
        let text: string;
        try {
            text = await readFile(join(databasePath, manifestName), "utf8");
        } catch (error) {
            if ((error as NodeJS.ErrnoException).code === "ENOENT") return [];
            throw new DocumentIndexError("read_manifest", {cause: error});
        }
        const manifest = await documentStage("validate_manifest", async () => manifestSchema.parse(JSON.parse(text)));
        if (manifest.embeddingModelId !== embeddingModelId) {
            throw new DocumentIndexError("embedding_model_mismatch");
        }
        if (!manifest.table) return [];
        const tableName = manifest.table;
        const table = await documentStage("open_index", async () => (await connect(databasePath)).openTable(tableName));
        const vector = await documentStage("embed_query", async () => {
            const result = await embeddings.embedQuery(query);
            if (!result.length || result.some(value => !Number.isFinite(value)) || !result.some(value => value !== 0)) {
                throw new Error("Invalid query embedding");
            }
            return result;
        });
        return documentStage("search_index", async () => {
            const rows = await table.vectorSearch(vector).distanceType("cosine").limit(3).toArray();
            return rows.map(row => resultSchema.parse(row))
                .filter(row => 1 - row._distance >= RETRIEVAL_MIN_SIMILARITY)
                .map(({id, title, content, source, chunk}) => ({id, title, content, source, chunk}));
        });
    };
}
