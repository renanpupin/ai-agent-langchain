import {randomUUID} from "node:crypto";
import {BaseCallbackHandler} from "@langchain/core/callbacks/base";
import {isAIMessage, isBaseMessage, isToolMessage} from "@langchain/core/messages";
import type {LLMResult} from "@langchain/core/outputs";
import type {Serialized} from "@langchain/core/load/serializable";

import {multiplyTool} from "../agent/tools/multiply.js";

type EventName = "run.started" | "run.finished" | "run.failed" | "run.limit_reached"
    | "tool.requested" | "tool.invalid_call" | "tool.started" | "tool.completed" | "tool.failed" | "tool.validation_rejected";

export type ChatEvent = {
    event: EventName;
    executionId: string;
    tool?: string;
    outcome?: string;
    durationMs?: number;
};

type EventSink = (event: ChatEvent) => void;

const knownTools = new Set([
    "multiply", "save_annotation", "retrieve_math_knowledge",
    "retrieve_math_semantically", "retrieve_math_from_lancedb", "retrieve_math_agentically", "retrieve_math_with_review",
]);
const safeToolName = (name: string) => knownTools.has(name) ? name : "unknown";
const isLimit = (error: unknown) => error instanceof Error && (
    error.name === "ToolCallLimitExceededError" || error.name === "ModelCallLimitMiddlewareError"
);

export function createChatEvents(sink: EventSink = event => console.info(JSON.stringify(event))) {
    const executionId = randomUUID();
    const started = Date.now();
    const tools = new Map<string, {name: string; callId?: string}>();
    const toolNodes = new Set<string>();
    const invalidCalls = new Set<string>();
    const startedCalls = new Set<string>();
    const failedCalls = new Set<string>();
    let proposed = 0;
    let limitReported = false;
    const emit = (event: Omit<ChatEvent, "executionId">) => sink({...event, executionId});

    class ToolEvents extends BaseCallbackHandler {
        name = "chat-tool-events";

        constructor() {
            super({_awaitHandler: true});
        }

        override handleLLMEnd(output: LLMResult, _runId: string, _parent?: string, tags?: string[]) {
            if (tags?.includes("purpose:rag-evaluation")) return;
            for (const generations of output.generations) {
                for (const generation of generations) {
                    if (!("message" in generation) || !isBaseMessage(generation.message) || !isAIMessage(generation.message)) continue;
                    for (const call of generation.message.tool_calls ?? []) {
                        proposed++;
                        emit({event: "tool.requested", tool: safeToolName(call.name)});
                        if (call.name === "multiply" && call.id && !multiplyTool.schema.safeParse(call.args).success) {
                            invalidCalls.add(call.id);
                        }
                    }
                    for (const _call of generation.message.invalid_tool_calls ?? []) {
                        proposed++;
                        emit({event: "tool.invalid_call"});
                    }
                }
            }
        }

        override handleToolStart(tool: Serialized, _input: string, runId: string, _parent?: string, _tags?: string[], _metadata?: Record<string, unknown>, runName?: string, toolCallId?: string) {
            const name = safeToolName(runName ?? tool.id.at(-1) ?? "unknown");
            tools.set(runId, {name, callId: toolCallId});
            if (toolCallId) startedCalls.add(toolCallId);
            emit({event: "tool.started", tool: name});
        }

        override handleToolEnd(output: unknown, runId: string) {
            const tool = tools.get(runId);
            tools.delete(runId);
            const failed = isToolMessage(output) && output.status === "error";
            if (failed && tool?.callId) failedCalls.add(tool.callId);
            emit({
                event: failed ? "tool.failed" : "tool.completed",
                tool: tool?.name,
            });
        }

        override handleToolError(_error: unknown, runId: string) {
            const tool = tools.get(runId);
            tools.delete(runId);
            if (tool?.callId) failedCalls.add(tool.callId);
            emit({event: "tool.failed", tool: tool?.name});
        }

        override handleChainError(error: unknown) {
            if (isLimit(error) && !limitReported) {
                limitReported = true;
                emit({event: "run.limit_reached"});
            }
        }

        override handleChainStart(_chain: Serialized, _inputs: Record<string, unknown>, runId: string, _runType?: string, _tags?: string[], metadata?: Record<string, unknown>) {
            if (metadata?.langgraph_node === "tools") toolNodes.add(runId);
        }

        override handleChainEnd(outputs: Record<string, unknown>, runId: string) {
            if (!toolNodes.delete(runId) || !Array.isArray(outputs.messages)) return;
            for (const message of outputs.messages) {
                if (!isBaseMessage(message) || !isToolMessage(message) || message.status !== "error") continue;
                const id = message.tool_call_id;
                if (failedCalls.has(id)) continue;
                failedCalls.add(id);
                if (invalidCalls.has(id) && !startedCalls.has(id)) {
                    emit({event: "tool.validation_rejected", tool: "multiply"});
                } else {
                    emit({event: "tool.failed", tool: safeToolName(message.name ?? "unknown")});
                }
            }
        }
    }

    return {
        callbacks: [new ToolEvents()],
        start: (kind: "chat" | "review", decision?: "approve" | "reject") =>
            emit({event: "run.started", outcome: decision ? `${kind}:${decision}` : kind}),
        finish: (outcome: string) => emit({
            event: "run.finished",
            outcome: `${outcome}; ${proposed} tool call(s) proposed`,
            durationMs: Date.now() - started,
        }),
        fail: (error: unknown) => {
            if (isLimit(error) && !limitReported) emit({event: "run.limit_reached"});
            emit({event: "run.failed", durationMs: Date.now() - started});
        },
    };
}
