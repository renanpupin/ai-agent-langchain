import {DocumentIndexError, type DocumentErrorStage} from "../agent/knowledge/document-errors.js";
import {RagWorkflowError, type RagStep} from "../agent/rag/types.js";

type Diagnostic = {
    category: "document_index" | "rag_workflow" | "agent";
    stage?: DocumentErrorStage | RagStep | "input";
    ragStep?: RagStep | "input";
};

export function safeErrorDiagnostic(error: unknown): Diagnostic {
    const seen = new Set<unknown>();
    let current: unknown = error;
    let ragStep: Diagnostic["ragStep"];
    while (current instanceof Error && !seen.has(current)) {
        seen.add(current);
        if (current instanceof RagWorkflowError && !ragStep) {
            if (["input", "search", "evaluate", "reformulate"].includes(current.step)) ragStep = current.step;
        }
        if (current instanceof DocumentIndexError) {
            return {category: "document_index", stage: current.stage, ...(ragStep ? {ragStep} : {})};
        }
        current = current.cause;
    }
    return ragStep ? {category: "rag_workflow", stage: ragStep} : {category: "agent"};
}
