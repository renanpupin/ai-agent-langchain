import {tool} from "langchain";
import * as z from "zod";

import {retrieveMathDocumentsByKeyword} from "../knowledge/retrieve-by-keyword.js";

export const retrieveMathKnowledgeTool = tool(
    ({query}) => {
        const documents = retrieveMathDocumentsByKeyword(query);
        return documents.length > 0
            ? JSON.stringify(documents)
            : "No matching math reference documents found.";
    },
    {
        name: "retrieve_math_knowledge",
        description: "Search math references by exact keywords, such as distributive, commutative or associative.",
        schema: z.object({
            query: z.string().trim().min(1).describe("The math concept or property to search for."),
        }),
    },
);
