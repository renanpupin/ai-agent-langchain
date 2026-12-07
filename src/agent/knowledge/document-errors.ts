export type DocumentErrorStage =
    | "load_documents" | "prepare_index" | "embed_documents" | "write_index" | "publish_index"
    | "read_manifest" | "validate_manifest" | "embedding_model_mismatch"
    | "open_index" | "embed_query" | "search_index";

const descriptions: Record<DocumentErrorStage, string> = {
    load_documents: "Could not load documents for ingestion.",
    prepare_index: "Could not prepare the document index.",
    embed_documents: "Could not generate valid document embeddings.",
    write_index: "Could not write the document index.",
    publish_index: "Could not publish the document index.",
    read_manifest: "Could not read the document index manifest.",
    validate_manifest: "The document index manifest is invalid.",
    embedding_model_mismatch: "Document index embedding model differs from configuration; reindex the documents.",
    open_index: "Could not open the document index.",
    embed_query: "Could not generate a valid query embedding.",
    search_index: "Could not search or validate the document index.",
};

export class DocumentIndexError extends Error {
    constructor(readonly stage: DocumentErrorStage, options?: {cause?: unknown}) {
        super(descriptions[stage], options);
        this.name = "DocumentIndexError";
    }
}

export async function documentStage<T>(stage: DocumentErrorStage, run: () => Promise<T>): Promise<T> {
    try {
        return await run();
    } catch (error) {
        if (error instanceof DocumentIndexError) throw error;
        throw new DocumentIndexError(stage, {cause: error});
    }
}
