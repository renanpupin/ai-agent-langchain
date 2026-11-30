import {tool} from "langchain";
import type {EmbeddingsInterface} from "@langchain/core/embeddings";
import * as z from "zod";

import {createMathRetriever} from "../knowledge/retrieve.js";

export function createRetrieveMathSemanticallyTool(embeddings: EmbeddingsInterface) {
    const retrieveMathDocuments = createMathRetriever(embeddings);
    return tool(
        async ({query}) => {
            const documents = await retrieveMathDocuments(query);
            return documents.length > 0
                ? JSON.stringify(documents)
                : "No matching math reference documents found.";
        },
        {
            name: "retrieve_math_semantically",
            description: "Search math references by meaning using embeddings, including queries without exact keywords.",
            schema: z.object({
                query: z.string().trim().min(1).describe("The math concept or property to search for."),
            }),
        },
    );
}
