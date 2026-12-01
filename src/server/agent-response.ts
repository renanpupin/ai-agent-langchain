import {isAIMessage, type BaseMessage} from "@langchain/core/messages";

export function getAgentAnswer(messages: BaseMessage[]): string {
    const last = messages.at(-1);
    if (!last || !isAIMessage(last) || !last.text.trim()) {
        throw new Error("Agent returned no text answer");
    }
    return last.text;
}
