import type {EmbeddingsInterface} from "@langchain/core/embeddings";
import {tool} from "langchain";
import * as z from "zod";

import {createLanceMathRetriever} from "../knowledge/retrieve-from-lancedb.js";

export function createRetrieveMathFromLanceDBTool(
    embeddings: EmbeddingsInterface,
    databasePath: string,
    embeddingModelId: string | undefined,
) {
    const retrieve = embeddingModelId
        ? createLanceMathRetriever(embeddings, databasePath, embeddingModelId)
        : undefined;
    return tool(
        async ({query}) => {
            if (!retrieve) {
                throw new Error("A LanceDB embedding model ID is required when using custom embeddings");
            }
            const documents = await retrieve(query);
            return documents.length > 0
                ? JSON.stringify(documents)
                : "No matching math reference documents found.";
        },
        {
            name: "retrieve_math_from_lancedb",
            description: "Search math references by meaning in the persistent local LanceDB vector database.",
            schema: z.object({
                query: z.string().trim().min(1).describe("The math concept or property to search for."),
            }),
        },
    );
}
