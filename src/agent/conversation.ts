import type {RunnableConfig} from "@langchain/core/runnables";

import type {MathAgent} from "./create-agent.js";

export function ask(
    agent: MathAgent,
    input: string,
    threadId: string,
    callbacks?: RunnableConfig["callbacks"],
) {
    return agent.invoke(
        {messages: [{role: "user", content: input}]},
        {configurable: {thread_id: threadId}, callbacks},
    );
}
