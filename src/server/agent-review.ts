import {Command} from "@langchain/langgraph";
import type {RunnableConfig} from "@langchain/core/runnables";
import {isToolApprovalInterrupt} from "langchain";

import type {MathAgent} from "../agent/create-agent.js";
import type {AnnotationStore} from "../agent/annotations/store.js";
import type {AgentApproval, AgentOutcome} from "./api.js";
import {getAgentAnswer} from "./agent-response.js";
import {annotationInputSchema, SAVE_ANNOTATION_TOOL_NAME} from "../agent/tools/save-annotation.js";
import {ragReviewInterruptSchema} from "../agent/rag/human-review.js";
import {REVIEWED_RETRIEVAL_TOOL_NAME} from "../agent/tools/retrieve-math-with-review.js";

type AgentResult = Awaited<ReturnType<MathAgent["invoke"]>>;

export function getAgentOutcome(result: AgentResult): AgentOutcome {
    for (const pending of result.__interrupt__ ?? []) {
        const parsed = ragReviewInterruptSchema.safeParse(pending.value);
        if (!parsed.success) continue;
        if (!pending.id) throw new Error("Agent interrupted for an unidentified RAG review");
        return {
            kind: "approval",
            interruptId: pending.id,
            toolCallId: parsed.data.toolCallId,
            toolName: REVIEWED_RETRIEVAL_TOOL_NAME,
            args: parsed.data,
            description: "Review the incomplete retrieval evidence before continuing. Approval does not make it sufficient.",
        };
    }
    const approvalInterrupt = result.__interrupt__?.find(isToolApprovalInterrupt);
    if (approvalInterrupt) {
        if (approvalInterrupt.value.name !== SAVE_ANNOTATION_TOOL_NAME || !approvalInterrupt.id) {
            throw new Error("Agent interrupted for an unsupported or unidentified tool call");
        }
        return {
            kind: "approval",
            interruptId: approvalInterrupt.id,
            toolCallId: approvalInterrupt.value.tool_call_id,
            toolName: approvalInterrupt.value.name,
            args: annotationInputSchema.parse(approvalInterrupt.value.args),
            description: approvalInterrupt.value.description,
        };
    }
    if (result.__interrupt__?.length) throw new Error("Agent returned an unsupported interrupt");
    return {kind: "answer", answer: getAgentAnswer(result.messages)};
}

export async function resumeAgentReview(
    agent: MathAgent,
    annotations: AnnotationStore,
    sessionId: string,
    approval: AgentApproval,
    decision: "approve" | "reject",
    callbacks?: RunnableConfig["callbacks"],
): Promise<AgentOutcome> {
    const resume = new Command({
        resume: {
            [approval.interruptId]: approval.toolName === REVIEWED_RETRIEVAL_TOOL_NAME
                ? {type: decision}
                : decision === "approve"
                ? {type: "approve"}
                : {type: "reject", message: "The human reviewer rejected this annotation."},
        },
    });

    try {
        const outcome = getAgentOutcome(await agent.invoke(resume, {configurable: {thread_id: sessionId}, callbacks}));
        if (approval.toolName === REVIEWED_RETRIEVAL_TOOL_NAME && outcome.kind === "answer") {
            return {
                kind: "answer",
                answer: decision === "reject"
                    ? "The retrieved evidence was rejected. No answer based on it is available."
                    : "The reviewed retrieval did not produce sufficient evidence to answer. Approval did not change that assessment.",
            };
        }
        return outcome;
    } catch (error) {
        if (decision === "approve" && annotations.get(sessionId, approval.toolCallId)) {
            console.error("Agent failed after the approved annotation was saved.");
            return {
                kind: "partial",
                saved: true,
                message: "Annotation saved, but the agent could not complete its response. The saved annotation was kept.",
            };
        }
        throw error;
    }
}
