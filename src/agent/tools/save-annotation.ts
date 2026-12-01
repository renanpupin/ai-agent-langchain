import type {ToolRuntime} from "@langchain/core/tools";
import {tool} from "langchain";
import * as z from "zod";

import type {AnnotationStore} from "../annotations/store.js";

export const SAVE_ANNOTATION_TOOL_NAME = "save_annotation";

export const annotationInputSchema = z.object({
    annotation: z.string().trim().min(1).max(1000),
}).strict();

export function createSaveAnnotationTool(store: AnnotationStore) {
    return tool(
        ({annotation}, runtime: ToolRuntime) => {
            const threadId = runtime.config.configurable?.thread_id;
            const toolCallId = runtime.toolCallId;
            if (typeof threadId !== "string" || !threadId || typeof toolCallId !== "string" || !toolCallId) {
                throw new Error("Saving an annotation requires a thread and tool call ID");
            }
            const saved = store.save(threadId, toolCallId, annotation);
            return `Annotation saved: ${saved.text}`;
        },
        {
            name: SAVE_ANNOTATION_TOOL_NAME,
            description: "Save a short annotation after a human approves it.",
            schema: annotationInputSchema,
        },
    );
}
