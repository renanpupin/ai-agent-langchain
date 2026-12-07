import "dotenv/config";
import {OpenAIEmbeddings} from "@langchain/openai";
import {EMBEDDING_MODEL, LANCEDB_PATH} from "../../config.js";
import {indexDocuments} from "./document-index.js";
import {safeErrorDiagnostic} from "../../reporting/safe-error.js";

const directory = process.argv[2];
if (!directory || process.argv.length !== 3) {
    console.error("Usage: npm run rag:ingest -- <document-directory>");
    process.exitCode = 1;
} else {
    try {
        const {chunks} = await indexDocuments(directory, LANCEDB_PATH, new OpenAIEmbeddings({model: EMBEDDING_MODEL}), EMBEDDING_MODEL);
        console.log(`Indexed ${chunks} chunks.`);
    } catch (error) {
        console.error(JSON.stringify({event: "document.ingest_failed", ...safeErrorDiagnostic(error)}));
        process.exitCode = 1;
    }
}
