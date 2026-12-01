import {randomUUID} from "node:crypto";
import Fastify from "fastify";
import * as z from "zod";
import {annotationInputSchema, SAVE_ANNOTATION_TOOL_NAME} from "../agent/tools/save-annotation.js";
import {detectSensitiveContent, redactSensitiveContent} from "./content-guardrails.js";
import type {RetrievalSource} from "./retrieval-sources.js";
import type {RunMetrics} from "../reporting/run-metrics.js";

const reviewSchema = z.object({
    sessionId: z.uuid(),
    approvalId: z.uuid(),
    decision: z.enum(["approve", "reject"]),
}).strict();

const requestSchema = z.object({
    sessionId: z.uuid(),
    message: z.string().trim().min(1).max(4000),
}).strict();

export interface AgentApproval {
    interruptId: string;
    toolCallId: string;
    toolName: string;
    args: Record<string, unknown>;
    description: string;
}

export type AgentOutcome = (
    | {kind: "answer"; answer: string}
    | {kind: "partial"; saved: boolean; message: string}
    | ({kind: "approval"} & AgentApproval)
) & {sources?: RetrievalSource[]; metrics?: RunMetrics};

type HandlerResult = string | AgentOutcome;
type ChatHandler = (message: string, sessionId: string) => Promise<HandlerResult>;
type ReviewHandler = (
    sessionId: string,
    approval: AgentApproval,
    decision: "approve" | "reject",
) => Promise<HandlerResult>;

export function createChatServer(chat: ChatHandler, review?: ReviewHandler) {
    const server = Fastify({bodyLimit: 16_384});
    const sessions = new Map<string, {
        busy: boolean;
        pending?: {
            approvalId: string;
            interruptId: string;
            toolCallId: string;
            toolName: string;
            args: Record<string, unknown>;
            description: string;
            blockedByGuardrail?: boolean;
        };
    }>();

    server.addHook("onRequest", async (request, reply) => {
        const host = request.headers.host ?? "";
        const origin = request.headers.origin;
        reply.header("Cache-Control", "no-store");
        if (!/^(localhost|127\.0\.0\.1)(:\d+)?$/i.test(host)
            || (origin && !/^http:\/\/(localhost|127\.0\.0\.1):(5173|4173)$/.test(origin))) {
            return reply.code(403).send({error: "Untrusted host or origin"});
        }
    });

    server.post("/api/sessions", async (_request, reply) => {
        const sessionId = randomUUID();
        sessions.set(sessionId, {busy: false});
        return reply.code(201).send({sessionId});
    });

    const presentOutcome = (
        sessionId: string,
        result: HandlerResult,
    ) => {
        const state = sessions.get(sessionId);
        if (!state) throw new Error("Session disappeared while processing a request");
        const outcome: AgentOutcome = typeof result === "string" ? {kind: "answer", answer: result} : result;
        const protectOutput = (text: string) => {
            const redacted = redactSensitiveContent(text);
            if (redacted.types.length === 0) return text;
            console.info(JSON.stringify({event: "guardrail.output_redacted", types: redacted.types}));
            return `[Guardrail: sensitive content was redacted.]\n\n${redacted.text}`;
        };
        const sources = outcome.sources?.map(({id, title}) => ({
            id: protectOutput(id),
            title: protectOutput(title),
        }));
        const sourceField = sources?.length ? {sources} : {};
        const metricsField = outcome.metrics ? {metrics: outcome.metrics} : {};
        if (outcome.kind === "answer") {
            state.pending = undefined;
            return {answer: protectOutput(outcome.answer), ...sourceField, ...metricsField};
        }
        if (outcome.kind === "partial") {
            state.pending = undefined;
            return {partial: {saved: outcome.saved, message: protectOutput(outcome.message)}, ...sourceField, ...metricsField};
        }
        if (!outcome.interruptId || !outcome.toolCallId || !outcome.toolName || !outcome.description) {
            throw new Error("Agent returned an incomplete approval request");
        }
        if (outcome.toolName !== SAVE_ANNOTATION_TOOL_NAME) {
            throw new Error("Agent returned an unsupported approval request");
        }
        const approvalArgs = annotationInputSchema.parse(outcome.args);
        const description = redactSensitiveContent(outcome.description);
        const annotation = redactSensitiveContent(approvalArgs.annotation);
        const blockedByGuardrail = description.types.length > 0 || annotation.types.length > 0;
        if (blockedByGuardrail) {
            console.info(JSON.stringify({
                event: "guardrail.approval_blocked",
                types: [...new Set([...description.types, ...annotation.types])],
            }));
        }
        const approvalId = randomUUID();
        state.pending = {
            interruptId: outcome.interruptId, toolCallId: outcome.toolCallId, toolName: outcome.toolName,
            args: outcome.args, description: outcome.description, approvalId, blockedByGuardrail,
        };
        return {
            approval: {
                approvalId,
                toolName: outcome.toolName,
                args: {...approvalArgs, annotation: annotation.text},
                description: description.text,
                ...(blockedByGuardrail ? {blockedByGuardrail: true} : {}),
            },
            ...sourceField,
            ...metricsField,
        };
    };

    server.post("/api/chat", async (request, reply) => {
        const parsed = requestSchema.safeParse(request.body);
        if (!parsed.success) {
            return reply.code(400).send({error: "Invalid session or message"});
        }
        const {sessionId, message} = parsed.data;
        if (!sessions.has(sessionId)) {
            return reply.code(404).send({error: "Session not found; start a new conversation"});
        }
        const session = sessions.get(sessionId);
        if (!session) {
            return reply.code(404).send({error: "Session not found; start a new conversation"});
        }
        if (session.busy) {
            return reply.code(409).send({error: "Another message is already being processed"});
        }
        if (session.pending) {
            return reply.code(409).send({error: "Resolve the pending approval before sending another message"});
        }
        const sensitiveTypes = detectSensitiveContent(message);
        if (sensitiveTypes.length > 0) {
            console.info(JSON.stringify({event: "guardrail.input_blocked", types: sensitiveTypes}));
            return reply.code(422).send({
                error: "Message blocked by the input guardrail: remove email addresses and payment card numbers before retrying.",
            });
        }
        session.busy = true;
        try {
            return presentOutcome(sessionId, await chat(message, sessionId));
        } catch (error) {
            request.log.error({err: error}, "Agent request failed");
            console.error("Agent request failed:", error);
            return reply.code(500).send({error: "Agent request failed; check the server logs"});
        } finally {
            session.busy = false;
        }
    });

    server.post("/api/review", async (request, reply) => {
        const parsed = reviewSchema.safeParse(request.body);
        if (!parsed.success) {
            return reply.code(400).send({error: "Invalid approval request"});
        }
        const {sessionId, approvalId, decision} = parsed.data;
        const session = sessions.get(sessionId);
        if (!session) {
            return reply.code(404).send({error: "Session not found; start a new conversation"});
        }
        if (session.busy) {
            return reply.code(409).send({error: "Another request is already being processed"});
        }
        if (!session.pending || session.pending.approvalId !== approvalId) {
            return reply.code(409).send({error: "Approval is no longer pending"});
        }
        if (!review) {
            return reply.code(503).send({error: "Approval handling is unavailable"});
        }
        if (session.pending.blockedByGuardrail && decision === "approve") {
            return reply.code(422).send({error: "This action contains sensitive content and cannot be approved. Reject it to continue."});
        }
        session.busy = true;
        try {
            const {approvalId: _approvalId, blockedByGuardrail: _blockedByGuardrail, ...approval} = session.pending;
            return presentOutcome(sessionId, await review(sessionId, approval, decision));
        } catch (error) {
            request.log.error({err: error}, "Agent approval failed");
            console.error("Agent approval failed:", error);
            return reply.code(500).send({error: "Agent approval failed; check the server logs"});
        } finally {
            session.busy = false;
        }
    });

    return server;
}
