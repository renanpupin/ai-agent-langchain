import type {MathAgent} from "../agent/create-agent.js";
import type {RunnableConfig} from "@langchain/core/runnables";
import type {AnnotationStore} from "../agent/annotations/store.js";
import {createChatEvents} from "../reporting/chat-events.js";
import {createRunMetrics} from "../reporting/run-metrics.js";
import {createRagEvents} from "../reporting/rag-events.js";
import {getAgentOutcome, resumeAgentReview} from "./agent-review.js";
import type {AgentApproval} from "./api.js";
import {createRetrievalSources} from "./retrieval-sources.js";

async function loggedRun(
    kind: "chat" | "review",
    run: (callbacks: RunnableConfig["callbacks"]) => Promise<ReturnType<typeof getAgentOutcome>>,
    decision?: "approve" | "reject",
) {
    const events = createChatEvents();
    const sources = createRetrievalSources();
    const metrics = createRunMetrics();
    const rag = createRagEvents();
    events.start(kind, decision);
    try {
        const outcome = await run([...events.callbacks, ...sources.callbacks, ...metrics.callbacks, ...rag.callbacks]);
        events.finish(outcome.kind);
        const retrieved = sources.getSources();
        const ragSteps = rag.getSteps();
        return {...outcome, ...(retrieved.length ? {sources: retrieved} : {}), metrics: metrics.getMetrics(),
            ...(ragSteps.length ? {ragSteps} : {})};
    } catch (error) {
        events.fail(error);
        throw error;
    }
}

export function createChatHandlers(agent: MathAgent, annotationStore: AnnotationStore) {
    return {
        chat: (message: string, sessionId: string) => loggedRun("chat", async callbacks => {
            const result = await agent.invoke(
                {messages: [{role: "user", content: message}]},
                {configurable: {thread_id: sessionId}, callbacks},
            );
            return getAgentOutcome(result);
        }),
        review: (sessionId: string, approval: AgentApproval, decision: "approve" | "reject") =>
            loggedRun("review", callbacks =>
                resumeAgentReview(agent, annotationStore, sessionId, approval, decision, callbacks), decision),
    };
}
