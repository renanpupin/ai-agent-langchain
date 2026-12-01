import {randomUUID} from "node:crypto";
import Fastify from "fastify";
import * as z from "zod";

const requestSchema = z.object({
    sessionId: z.uuid(),
    message: z.string().trim().min(1).max(4000),
}).strict();

type ChatHandler = (message: string, sessionId: string) => Promise<string>;

export function createChatServer(chat: ChatHandler) {
    const server = Fastify({bodyLimit: 16_384});
    const sessions = new Map<string, boolean>();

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
        sessions.set(sessionId, false);
        return reply.code(201).send({sessionId});
    });

    server.post("/api/chat", async (request, reply) => {
        const parsed = requestSchema.safeParse(request.body);
        if (!parsed.success) {
            return reply.code(400).send({error: "Invalid session or message"});
        }
        const {sessionId, message} = parsed.data;
        if (!sessions.has(sessionId)) {
            return reply.code(404).send({error: "Session not found; start a new conversation"});
        }
        if (sessions.get(sessionId)) {
            return reply.code(409).send({error: "Another message is already being processed"});
        }
        sessions.set(sessionId, true);
        try {
            return {answer: await chat(message, sessionId)};
        } catch (error) {
            request.log.error({err: error}, "Agent request failed");
            console.error("Agent request failed:", error);
            return reply.code(500).send({error: "Agent request failed; check the server logs"});
        } finally {
            sessions.set(sessionId, false);
        }
    });

    return server;
}
