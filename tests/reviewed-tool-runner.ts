import {randomUUID} from "node:crypto";
import {isToolMessage} from "@langchain/core/messages";
import type {RunnableConfig} from "@langchain/core/runnables";
import {Annotation, Command, END, MemorySaver, START, StateGraph} from "@langchain/langgraph";
import type {createReviewedRetrievalTool} from "../src/agent/tools/retrieve-math-with-review.js";

export async function invokeReviewedTool(
    tool: ReturnType<typeof createReviewedRetrievalTool>,
    query: string,
    callbacks?: RunnableConfig["callbacks"],
    decision: "approve" | "reject" = "approve",
): Promise<string> {
    const State = Annotation.Root({output: Annotation<string>()});
    const graph = new StateGraph(State)
        .addNode("tool", async (_state, config) => {
            const result = await tool.invoke(
                {type: "tool_call", id: "call", name: tool.name, args: {query}},
                {...config, toolCallId: "call"},
            );
            if (!isToolMessage(result) || typeof result.content !== "string") throw new Error("Invalid tool result");
            return {output: result.content};
        })
        .addEdge(START, "tool")
        .addEdge("tool", END)
        .compile({checkpointer: new MemorySaver()});
    const config = {configurable: {thread_id: randomUUID()}, callbacks};
    let output = await graph.invoke({}, config);
    const pending = (output as typeof output & {__interrupt__?: Array<{id?: string}>}).__interrupt__?.[0];
    if (pending) {
        if (!pending.id) throw new Error("Missing interrupt ID");
        output = await graph.invoke(new Command({resume: {[pending.id]: {type: decision}}}), config);
    }
    return output.output;
}
