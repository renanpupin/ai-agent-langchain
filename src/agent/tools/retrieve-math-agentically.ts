import {tool} from "langchain";
import * as z from "zod";
import {createAgenticMathRetriever} from "../knowledge/agentic-retrieve.js";
import {retrieveMathDocumentsByKeyword} from "../knowledge/retrieve-by-keyword.js";

const retrieve = createAgenticMathRetriever(retrieveMathDocumentsByKeyword);

export const retrieveMathAgenticallyTool = tool(
    async ({query}) => {
        const documents = await retrieve(query);
        return documents.length ? JSON.stringify(documents) : "No matching math reference documents found.";
    },
    {
        name: "retrieve_math_agentically",
        description: "Search math references with a bounded evaluate-and-reformulate keyword workflow. Use for agentic RAG or when a bounded retry is requested.",
        schema: z.object({query: z.string().trim().min(1).describe("The math concept or property to search for.")}),
    },
);
