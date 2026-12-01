import "dotenv/config";

import {agent} from "../agent/agent.js";
import {annotationStore} from "../agent/annotations/store.js";
import {getAgentOutcome, resumeAgentReview} from "./agent-review.js";
import {createChatServer} from "./api.js";
import {createChatEvents} from "../reporting/chat-events.js";

async function loggedRun(
    kind: "chat" | "review",
    run: (callbacks: ReturnType<typeof createChatEvents>["callbacks"]) => Promise<ReturnType<typeof getAgentOutcome>>,
    decision?: "approve" | "reject",
) {
    const events = createChatEvents();
    events.start(kind, decision);
    try {
        const outcome = await run(events.callbacks);
        events.finish(outcome.kind);
        return outcome;
    } catch (error) {
        events.fail(error);
        throw error;
    }
}

const server = createChatServer(
    (message, sessionId) => loggedRun("chat", async callbacks => {
        const result = await agent.invoke(
            {messages: [{role: "user", content: message}]},
            {configurable: {thread_id: sessionId}, callbacks},
        );
        return getAgentOutcome(result);
    }),
    (sessionId, approval, decision) => loggedRun("review", callbacks =>
        resumeAgentReview(agent, annotationStore, sessionId, approval, decision, callbacks), decision),
);

await server.listen({port: 3001, host: "127.0.0.1"});
console.log("Agent API listening at http://127.0.0.1:3001");
