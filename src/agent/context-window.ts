import {isHumanMessage, isSystemMessage, type BaseMessage} from "@langchain/core/messages";
import {createMiddleware} from "langchain";

export const MAX_CONTEXT_TURNS = 6;

export function selectRecentTurns(messages: BaseMessage[], maxTurns = MAX_CONTEXT_TURNS): BaseMessage[] {
    if (!Number.isInteger(maxTurns) || maxTurns < 1) throw new Error("Context turn limit must be a positive integer");
    const humanIndices = messages.flatMap((message, index) => isHumanMessage(message) ? [index] : []);
    if (humanIndices.length <= maxTurns) return messages;
    const start = humanIndices[humanIndices.length - maxTurns];
    return [...messages.slice(0, start).filter(isSystemMessage), ...messages.slice(start)];
}

export function createContextWindow() {
    return createMiddleware({
        name: "RecentConversationTurns",
        wrapModelCall: (request, handler) => handler({
            ...request,
            messages: selectRecentTurns(request.messages),
        }),
    });
}
