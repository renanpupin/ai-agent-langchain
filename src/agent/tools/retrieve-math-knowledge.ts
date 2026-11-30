import {tool} from "langchain";
import * as z from "zod";

import {retrieveMathDocuments} from "../knowledge/retrieve.js";

export const retrieveMathKnowledgeTool = tool(
    ({query}) => {
        const documents = retrieveMathDocuments(query);
        return documents.length > 0
            ? JSON.stringify(documents)
            : "No matching math reference documents found.";
    },
    {
        name: "retrieve_math_knowledge",
        description: "Search local math reference documents for a named mathematical property or concept.",
        schema: z.object({
            query: z.string().trim().min(1).describe("The math concept or property to search for."),
        }),
    },
);
