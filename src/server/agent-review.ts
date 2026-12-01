import {Command} from "@langchain/langgraph";
import type {RunnableConfig} from "@langchain/core/runnables";
import {isToolApprovalInterrupt} from "langchain";

import type {MathAgent} from "../agent/create-agent.js";
import type {AnnotationStore} from "../agent/annotations/store.js";
import type {AgentApproval, AgentOutcome} from "./api.js";
import {getAgentAnswer} from "./agent-response.js";
import {annotationInputSchema, SAVE_ANNOTATION_TOOL_NAME} from "../agent/tools/save-annotation.js";

type AgentResult = Awaited<ReturnType<MathAgent["invoke"]>>;

export function getAgentOutcome(result: AgentResult): AgentOutcome {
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
            [approval.interruptId]: decision === "approve"
                ? {type: "approve"}
                : {type: "reject", message: "The human reviewer rejected this annotation."},
        },
    });

    try {
        return getAgentOutcome(await agent.invoke(resume, {configurable: {thread_id: sessionId}, callbacks}));
    } catch (error) {
        if (decision === "approve" && annotations.get(sessionId, approval.toolCallId)) {
            console.error("Agent failed after the approved annotation was saved:", error);
            return {
                kind: "partial",
                saved: true,
                message: "Annotation saved, but the agent could not complete its response. The saved annotation was kept.",
            };
        }
        throw error;
    }
}
