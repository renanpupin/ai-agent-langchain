import assert from "node:assert/strict";
import {test} from "node:test";
import {AIMessage, type BaseMessage} from "@langchain/core/messages";
import {FakeListChatModel} from "@langchain/core/utils/testing";
import {Command} from "@langchain/langgraph";
import {isToolApprovalInterrupt} from "langchain";

import {createMathAgent} from "../src/agent/create-agent.js";
import {AnnotationStore} from "../src/agent/annotations/store.js";
import {MAX_MODEL_CALLS_PER_RUN} from "../src/agent/guardrails.js";
import {annotationInputSchema} from "../src/agent/tools/save-annotation.js";
import {resumeAgentReview} from "../src/server/agent-review.js";
import {createChatEvents, type ChatEvent} from "../src/reporting/chat-events.js";
import {FakeMathEmbeddings} from "./fake-embeddings.js";

class SaveAnnotationModel extends FakeListChatModel {
    readonly inputs: BaseMessage[][] = [];

    override bindTools(): this {
        return this;
    }

    override async _generate(...args: Parameters<FakeListChatModel["_generate"]>) {
        this.inputs.push(args[0]);
        const message = this.inputs.length === 1
            ? new AIMessage({
                content: "",
                tool_calls: [{
                    name: "save_annotation",
                    args: {annotation: "A reviewed note"},
                    id: "annotation-call",
                    type: "tool_call",
                }],
            })
            : new AIMessage("The annotation request has been handled.");
        return {generations: [{message, text: message.content.toString()}]};
    }
}

for (const decision of ["approve", "reject"] as const) {
    test(`annotation is only written after the HITL ${decision} decision`, async () => {
        const store = new AnnotationStore();
        const model = new SaveAnnotationModel({responses: ["unused"]});
        const agent = createMathAgent(
            model,
            new FakeMathEmbeddings(),
            {path: ".test-lancedb", embeddingModelId: "test"},
            store,
        );
        const config = {configurable: {thread_id: `hitl-${decision}`}};

        const interrupted = await agent.invoke(
            {messages: [{role: "user", content: "Save this annotation"}]},
            config,
        );
        const interrupt = interrupted.__interrupt__?.find(isToolApprovalInterrupt);
        assert.ok(interrupt);
        assert.equal(interrupt.value.name, "save_annotation");
        assert.equal(interrupt.value.args.annotation, "A reviewed note");
        assert.deepEqual(store.list(`hitl-${decision}`), []);

        const resumed = await agent.invoke(
            new Command({
                resume: {
                    [interrupt.id!]: decision === "approve"
                        ? {type: "approve"}
                        : {type: "reject", message: "Rejected by test"},
                },
            }),
            config,
        );
        if (decision === "approve") {
            assert.deepEqual(store.list(`hitl-${decision}`).map(annotation => annotation.text), ["A reviewed note"]);
            const toolMessage = model.inputs.at(-1)?.find(message => message.getType() === "tool");
            assert.ok(toolMessage);
            assert.match(String(toolMessage.content), /Annotation saved: A reviewed note/);
        } else {
            assert.deepEqual(store.list(`hitl-${decision}`), []);
            const toolMessage = model.inputs.at(-1)?.find(message => message.getType() === "tool");
            assert.ok(toolMessage);
            assert.match(String(toolMessage.content), /rejected/i);
        }
        assert.match(String(resumed.messages.at(-1)?.content), /annotation request/i);
    });
}

test("annotation store isolates threads and makes tool-call retries idempotent", () => {
    const store = new AnnotationStore();
    const first = store.save("thread-a", "call-a", "note");
    const replay = store.save("thread-a", "call-a", "note");
    assert.equal(first.id, replay.id);
    assert.equal(store.list("thread-a").length, 1);
    assert.deepEqual(store.list("thread-b"), []);
    assert.throws(() => store.save("thread-a", "call-a", "changed"), /different content/);
});

test("annotation input is trimmed, bounded, and rejects extra fields", () => {
    assert.deepEqual(annotationInputSchema.parse({annotation: "  note  "}), {annotation: "note"});
    assert.equal(annotationInputSchema.safeParse({annotation: " "}).success, false);
    assert.equal(annotationInputSchema.safeParse({annotation: "x".repeat(1001)}).success, false);
    assert.equal(annotationInputSchema.safeParse({annotation: "note", threadId: "another-thread"}).success, false);
});

test("approval persists an annotation even when the model limit blocks the follow-up call", async () => {
    class ModelAtLimit extends FakeListChatModel {
        calls = 0;

        override bindTools(): this {
            return this;
        }

        override async _generate(...args: Parameters<FakeListChatModel["_generate"]>) {
            this.calls++;
            const message = this.calls < MAX_MODEL_CALLS_PER_RUN
                ? new AIMessage({
                    content: "",
                    tool_calls: [{
                        name: "multiply",
                        args: {result: {a: 2, b: 3}},
                        id: `multiply-${this.calls}`,
                        type: "tool_call",
                    }],
                })
                : new AIMessage({
                    content: "",
                    tool_calls: [{
                        name: "save_annotation",
                        args: {annotation: "Saved before response limit"},
                        id: "annotation-at-limit",
                        type: "tool_call",
                    }],
                });
            return {generations: [{message, text: message.content.toString()}]};
        }
    }

    const threadId = "annotation-at-model-limit";
    const store = new AnnotationStore();
    const model = new ModelAtLimit({responses: ["unused"]});
    const agent = createMathAgent(
        model,
        new FakeMathEmbeddings(),
        {path: ".test-lancedb", embeddingModelId: "test"},
        store,
    );
    const interrupted = await agent.invoke(
        {messages: [{role: "user", content: "Save this annotation"}]},
        {configurable: {thread_id: threadId}},
    );
    const interrupt = interrupted.__interrupt__?.find(isToolApprovalInterrupt);
    assert.ok(interrupt);
    assert.equal(model.calls, MAX_MODEL_CALLS_PER_RUN);
    assert.deepEqual(store.list(threadId), []);

    const events: ChatEvent[] = [];
    const logger = createChatEvents(event => events.push(event));
    const outcome = await resumeAgentReview(
        agent,
        store,
        threadId,
        {
            interruptId: interrupt.id!,
            toolCallId: interrupt.value.tool_call_id,
            toolName: interrupt.value.name,
            args: annotationInputSchema.parse(interrupt.value.args),
            description: interrupt.value.description,
        },
        "approve",
        logger.callbacks,
    );
    assert.deepEqual(outcome, {
        kind: "partial",
        saved: true,
        message: "Annotation saved, but the agent could not complete its response. The saved annotation was kept.",
    });
    assert.equal(model.calls, MAX_MODEL_CALLS_PER_RUN);
    assert.equal(events.filter(event => event.event === "run.limit_reached").length, 1);
    assert.deepEqual(store.list(threadId).map(annotation => annotation.text), ["Saved before response limit"]);
});

test("replaying an approved tool call with the same ID does not save twice", async () => {
    class RepeatedAnnotationModel extends FakeListChatModel {
        calls = 0;

        override bindTools(): this {
            return this;
        }

        override async _generate(...args: Parameters<FakeListChatModel["_generate"]>) {
            this.calls++;
            const message = this.calls <= 2
                ? new AIMessage({
                    content: "",
                    tool_calls: [{
                        name: "save_annotation",
                        args: {annotation: "One saved annotation"},
                        id: "replayed-annotation-call",
                        type: "tool_call",
                    }],
                })
                : new AIMessage("Annotation saved.");
            return {generations: [{message, text: message.content.toString()}]};
        }
    }

    const threadId = "retry-thread";
    const store = new AnnotationStore();
    const model = new RepeatedAnnotationModel({responses: ["unused"]});
    const agent = createMathAgent(
        model,
        new FakeMathEmbeddings(),
        {path: ".test-lancedb", embeddingModelId: "test"},
        store,
    );
    const config = {configurable: {thread_id: threadId}};

    const firstInterrupt = (await agent.invoke(
        {messages: [{role: "user", content: "Save this annotation"}]},
        config,
    )).__interrupt__?.find(isToolApprovalInterrupt);
    assert.ok(firstInterrupt);
    const firstApproval = await resumeAgentReview(agent, store, threadId, {
        interruptId: firstInterrupt.id!,
        toolCallId: firstInterrupt.value.tool_call_id,
        toolName: firstInterrupt.value.name,
        args: annotationInputSchema.parse(firstInterrupt.value.args),
        description: firstInterrupt.value.description,
    }, "approve");
    assert.equal(firstApproval.kind, "approval");
    if (firstApproval.kind !== "approval") throw new Error("Expected a second approval request");
    assert.equal(store.list(threadId).length, 1);

    const secondApproval = await resumeAgentReview(agent, store, threadId, firstApproval, "approve");
    assert.deepEqual(secondApproval, {kind: "answer", answer: "Annotation saved."});
    assert.equal(store.list(threadId).length, 1);
    assert.equal(store.list(threadId)[0].text, "One saved annotation");
});
