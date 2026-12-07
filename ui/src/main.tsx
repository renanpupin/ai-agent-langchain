import {StrictMode, useMemo, useRef, useState} from "react";
import {createRoot} from "react-dom/client";
import {
    AssistantRuntimeProvider,
    AuiIf,
    ComposerPrimitive,
    MessagePrimitive,
    ThreadPrimitive,
    useLocalRuntime,
    type ChatModelAdapter,
} from "@assistant-ui/react";
import {MarkdownTextPrimitive} from "@assistant-ui/react-markdown";

import "./style.css";

type Approval = {
    approvalId: string;
    description: string;
    blockedByGuardrail?: boolean;
} & (
    | {toolName: "save_annotation"; args: {annotation: string}}
    | {toolName: "retrieve_math_with_review"; args: {
        status: "partial" | "not_found";
        documents: {id: string; title?: string; content: string; source?: string; chunk?: number}[];
    }}
);

function approvalMessage(approval: Approval) {
    return approval.toolName === "save_annotation"
        ? "This annotation is waiting for your approval."
        : "The incomplete retrieval is waiting for your review.";
}
type Source = {id: string; title: string};
type Metrics = {
    durationMs: number;
    modelCalls: number;
    measuredModelCalls: number;
    inputTokens: number | null;
    outputTokens: number | null;
    estimatedCostUsd: number | null;
};
type RagStep = {
    step: "search" | "evaluate" | "reformulate";
    attempt: number;
    outcome: "completed" | "failed";
    durationMs: number;
    modelCalls: number;
    measuredModelCalls: number;
    estimatedCostUsd: number | null;
};

function getRagSteps(data: object): RagStep[] {
    if (!("ragSteps" in data) || !Array.isArray(data.ragSteps)) return [];
    return data.ragSteps.filter((item: unknown): item is RagStep => {
        if (typeof item !== "object" || item === null) return false;
        const step = item as RagStep;
        return ["search", "evaluate", "reformulate"].includes(step.step)
            && ["completed", "failed"].includes(step.outcome)
            && Number.isInteger(step.attempt) && step.attempt > 0
            && Number.isFinite(step.durationMs) && step.durationMs >= 0
            && Number.isInteger(step.modelCalls) && step.modelCalls >= 0
            && Number.isInteger(step.measuredModelCalls) && step.measuredModelCalls >= 0
            && step.measuredModelCalls <= step.modelCalls
            && (step.estimatedCostUsd === null || (Number.isFinite(step.estimatedCostUsd) && step.estimatedCostUsd >= 0));
    });
}

function RagSteps({steps}: {steps: RagStep[]}) {
    if (!steps.length) return null;
    const labels = {search: "Search", evaluate: "Evaluation", reformulate: "Reformulation"};
    return (
        <section className="rag-steps" aria-label="Agentic RAG workflow">
            <strong>Agentic RAG workflow</strong>
            <ol>{steps.map((step, index) => (
                <li key={index}>
                    {labels[step.step]} · attempt {step.attempt} · {step.outcome} · {(step.durationMs / 1000).toFixed(2)} s
                    {" · "}Estimated model cost: {step.estimatedCostUsd === null ? "unavailable" : `$${step.estimatedCostUsd.toFixed(8)}`}
                    {step.measuredModelCalls < step.modelCalls ? " (usage incomplete)" : ""}
                </li>
            ))}</ol>
            <span>Costs exclude embeddings and use configured model prices.</span>
        </section>
    );
}

function getMetrics(data: object): Metrics | null {
    if (!("metrics" in data) || typeof data.metrics !== "object" || data.metrics === null) return null;
    const m = data.metrics;
    const numberOrNull = (value: unknown) => value === null || (typeof value === "number" && Number.isFinite(value));
    if (!("durationMs" in m) || typeof m.durationMs !== "number"
        || !("modelCalls" in m) || typeof m.modelCalls !== "number"
        || !("measuredModelCalls" in m) || typeof m.measuredModelCalls !== "number"
        || !("inputTokens" in m) || !numberOrNull(m.inputTokens)
        || !("outputTokens" in m) || !numberOrNull(m.outputTokens)
        || !("estimatedCostUsd" in m) || !numberOrNull(m.estimatedCostUsd)) return null;
    return {
        durationMs: m.durationMs, modelCalls: m.modelCalls, measuredModelCalls: m.measuredModelCalls,
        inputTokens: typeof m.inputTokens === "number" ? m.inputTokens : null,
        outputTokens: typeof m.outputTokens === "number" ? m.outputTokens : null,
        estimatedCostUsd: typeof m.estimatedCostUsd === "number" ? m.estimatedCostUsd : null,
    };
}

function ExecutionMetrics({metrics}: {metrics: Metrics | null}) {
    if (!metrics) return null;
    const incomplete = metrics.measuredModelCalls < metrics.modelCalls;
    return (
        <section className="execution-metrics" aria-label="Execution metrics">
            <strong>Execution</strong>
            <div>Duration: {(metrics.durationMs / 1000).toFixed(2)} s · Model calls: {metrics.modelCalls}</div>
            <div>Tokens {incomplete ? "(partial)" : ""}: {metrics.inputTokens ?? "unavailable"} input / {metrics.outputTokens ?? "unavailable"} output</div>
            <div>Estimated model cost: {metrics.estimatedCostUsd === null ? "unavailable" : `$${metrics.estimatedCostUsd.toFixed(8)}`} (excludes embeddings)</div>
        </section>
    );
}

function getSources(data: object): Source[] {
    if (!("sources" in data) || !Array.isArray(data.sources)) return [];
    return data.sources.filter((source: unknown): source is Source =>
        typeof source === "object" && source !== null
        && "id" in source && typeof source.id === "string"
        && "title" in source && typeof source.title === "string");
}

function Sources({sources}: {sources: Source[]}) {
    if (!sources.length) return null;
    return (
        <section className="sources" aria-label="Retrieved sources">
            <strong>Retrieved sources</strong>
            <ul>{sources.map(source => <li key={source.id}>{source.title} <span>({source.id})</span></li>)}</ul>
        </section>
    );
}

function MarkdownText() {
    return <MarkdownTextPrimitive />;
}

async function post(path: string, body: object, signal?: AbortSignal): Promise<unknown> {
    const response = await fetch(path, {
        method: "POST",
        headers: {"Content-Type": "application/json"},
        body: JSON.stringify(body),
        signal,
    });
    const data: unknown = await response.json();
    if (!response.ok) {
        const detail = typeof data === "object" && data !== null && "error" in data && typeof data.error === "string"
            ? data.error : `HTTP ${response.status}`;
        throw new Error(detail);
    }
    return data;
}

function Chat() {
    const session = useRef<Promise<string> | null>(null);
    const [error, setError] = useState<string | null>(null);
    const [approval, setApproval] = useState<Approval | null>(null);
    const [reviewing, setReviewing] = useState(false);
    const adapter = useMemo<ChatModelAdapter>(() => ({
        async run({messages, abortSignal}) {
            setError(null);
            setApproval(null);
            try {
                if (!session.current) {
                    session.current = post("/api/sessions", {}).then(data => {
                        if (typeof data !== "object" || data === null || !("sessionId" in data) || typeof data.sessionId !== "string") {
                            throw new Error("Invalid session response");
                        }
                        return data.sessionId;
                    }).catch(error => {
                        session.current = null;
                        throw error;
                    });
                }
                const sessionId = await session.current;
                const lastMessage = messages.at(-1);
                if (lastMessage?.role !== "user") throw new Error("Expected a user message");
                const message = lastMessage.content
                    .filter(part => part.type === "text")
                    .map(part => part.text)
                    .join("\n");
                const data = await post("/api/chat", {sessionId, message}, abortSignal);
                if (typeof data !== "object" || data === null) {
                    throw new Error("Invalid response from the agent");
                }
                if ("answer" in data && typeof data.answer === "string") {
                    return {content: [{type: "text", text: data.answer}], metadata: {custom: {sources: getSources(data), metrics: getMetrics(data), ragSteps: getRagSteps(data)}}};
                }
                if ("approval" in data && isApproval(data.approval)) {
                    setApproval(data.approval);
                    return {
                        content: [{type: "text", text: approvalMessage(data.approval)}],
                        metadata: {custom: {sources: getSources(data), metrics: getMetrics(data), ragSteps: getRagSteps(data)}},
                    };
                }
                throw new Error("Invalid response from the agent");
            } catch (error) {
                setError(error instanceof Error ? error.message : "The request failed");
                throw error;
            }
        },
    }), []);
    const runtime = useLocalRuntime(adapter);

    async function decideApproval(decision: "approve" | "reject") {
        if (!approval || reviewing) return;
        setReviewing(true);
        setError(null);
        try {
            if (!session.current) throw new Error("Conversation session is unavailable");
            const sessionId = await session.current;
            const data = await post("/api/review", {
                sessionId,
                approvalId: approval.approvalId,
                decision,
            });
            if (typeof data !== "object" || data === null) {
                throw new Error("Invalid response from approval");
            }
            const sources = getSources(data);
            let text: string;
            if ("answer" in data && typeof data.answer === "string") {
                setApproval(null);
                text = data.answer;
            } else if ("partial" in data && isPartialReview(data.partial)) {
                setApproval(null);
                text = data.partial.message;
            } else if ("approval" in data && isApproval(data.approval)) {
                setApproval(data.approval);
                text = approvalMessage(data.approval);
            } else {
                throw new Error("Invalid response from approval");
            }
            runtime.thread.append({
                role: "assistant",
                content: [{type: "text", text}],
                metadata: {custom: {sources, metrics: getMetrics(data), ragSteps: getRagSteps(data)}},
                startRun: false,
            });
        } catch (error) {
            setError(error instanceof Error ? error.message : "The approval request failed");
        } finally {
            setReviewing(false);
        }
    }

    return (
        <AssistantRuntimeProvider runtime={runtime}>
            <ThreadPrimitive.Root className="thread">
                <ThreadPrimitive.Viewport className="messages">
                    <div className="thread-content">
                        <ThreadPrimitive.Empty>
                            <div className="welcome">
                                <span className="welcome-icon" aria-hidden="true">✦</span>
                                <h2>How can I help you today?</h2>
                                <p>Ask a math question or explore the reference documents.</p>
                            </div>
                        </ThreadPrimitive.Empty>
                        <div className="message-list">
                            <ThreadPrimitive.Messages>
                                {({message}) => (
                                    <MessagePrimitive.Root className={`message ${message.role}`}>
                                        {message.role !== "user" && <span className="agent-icon" aria-hidden="true">✦</span>}
                                        <div className="message-content">
                                            {message.role === "user"
                                                ? <MessagePrimitive.Parts />
                                                : <MessagePrimitive.Parts components={{Text: MarkdownText}} />}
                                            {message.role === "assistant" && (
                                                <Sources sources={getSources(message.metadata.custom)} />
                                            )}
                                            {message.role === "assistant" && (
                                                <ExecutionMetrics metrics={getMetrics(message.metadata.custom)} />
                                            )}
                                            {message.role === "assistant" && (
                                                <RagSteps steps={getRagSteps(message.metadata.custom)} />
                                            )}
                                        </div>
                                    </MessagePrimitive.Root>
                                )}
                            </ThreadPrimitive.Messages>
                            <AuiIf condition={state => state.thread.isRunning}>
                                <div className="thinking" role="status"><span className="agent-icon" aria-hidden="true">✦</span> Thinking...</div>
                            </AuiIf>
                        </div>
                        <ThreadPrimitive.ViewportFooter className="footer">
                            {error && <p className="error" role="alert">{error}</p>}
                            {approval && (
                                <section className="approval" aria-labelledby="approval-heading">
                                    <h2 id="approval-heading">Approval required</h2>
                                    <p>{approval.description}</p>
                                    {approval.toolName === "save_annotation"
                                        ? <blockquote>{approval.args.annotation}</blockquote>
                                        : <>
                                            <p>Retrieval status: {approval.args.status}. Approval does not make the evidence sufficient.</p>
                                            {approval.args.documents.length === 0
                                                ? <p>No relevant evidence was found.</p>
                                                : <ul>{approval.args.documents.map((document, index) => (
                                                    <li key={`${document.id}-${index}`}>
                                                        <strong>{document.title ?? document.id}</strong>
                                                        {document.source && <div>{document.source}</div>}
                                                        {document.chunk !== undefined && <div>Chunk {document.chunk}</div>}
                                                        <blockquote>{document.content}</blockquote>
                                                    </li>
                                                ))}</ul>}
                                        </>}
                                    {approval.blockedByGuardrail && (
                                        <p role="alert">This action contains sensitive content and cannot be approved. Reject it to continue.</p>
                                    )}
                                    <div className="approval-actions">
                                        <button disabled={reviewing} onClick={() => void decideApproval("reject")}>
                                            Reject
                                        </button>
                                        <button disabled={reviewing || approval.blockedByGuardrail} onClick={() => void decideApproval("approve")}>
                                            {reviewing ? "Processing..." : approval.toolName === "save_annotation" ? "Approve and save" : "Approve review"}
                                        </button>
                                    </div>
                                </section>
                            )}
                            <ComposerPrimitive.Root className="composer">
                                <ComposerPrimitive.Input aria-label="Message" placeholder="Send a message..." />
                                <div className="composer-actions">
                                    <span>Math agent</span>
                                    <ComposerPrimitive.Send aria-label="Send message" title="Send message">
                                        <svg viewBox="0 0 24 24" fill="none" stroke="currentColor" strokeWidth="2" aria-hidden="true"><path d="M12 19V5M5 12l7-7 7 7" /></svg>
                                    </ComposerPrimitive.Send>
                                </div>
                            </ComposerPrimitive.Root>
                            <small>AI can make mistakes. Check important information.</small>
                        </ThreadPrimitive.ViewportFooter>
                    </div>
                </ThreadPrimitive.Viewport>
            </ThreadPrimitive.Root>
        </AssistantRuntimeProvider>
    );
}

function isApproval(value: unknown): value is Approval {
    if (typeof value !== "object" || value === null) return false;
    if (!("approvalId" in value) || typeof value.approvalId !== "string"
        || !("toolName" in value) || !("description" in value) || typeof value.description !== "string"
        || ("blockedByGuardrail" in value && typeof value.blockedByGuardrail !== "boolean")
        || !("args" in value) || typeof value.args !== "object" || value.args === null) return false;
    if (value.toolName === "save_annotation") {
        return "annotation" in value.args && typeof value.args.annotation === "string";
    }
    if (value.toolName !== "retrieve_math_with_review"
        || !("status" in value.args) || !["partial", "not_found"].includes(String(value.args.status))
        || !("documents" in value.args) || !Array.isArray(value.args.documents)) return false;
    return value.args.documents.every((document: unknown) =>
        typeof document === "object" && document !== null
        && "id" in document && typeof document.id === "string"
        && "content" in document && typeof document.content === "string"
        && (!("title" in document) || typeof document.title === "string")
        && (!("source" in document) || typeof document.source === "string")
        && (!("chunk" in document) || (typeof document.chunk === "number"
            && Number.isInteger(document.chunk) && document.chunk > 0)));
}

function isPartialReview(value: unknown): value is {saved: boolean; message: string} {
    if (typeof value !== "object" || value === null) return false;
    return "saved" in value && typeof value.saved === "boolean"
        && "message" in value && typeof value.message === "string";
}

function App() {
    const [conversation, setConversation] = useState(0);
    return (
        <main>
            <header>
                <h1><span className="brand-icon" aria-hidden="true">✦</span> Math Agent</h1>
                <button className="new-chat" onClick={() => setConversation(id => id + 1)}>
                    <span aria-hidden="true">＋</span> New chat
                </button>
            </header>
            <Chat key={conversation} />
        </main>
    );
}

const root = document.getElementById("root");
if (!root) throw new Error("Missing root element");
createRoot(root).render(<StrictMode><App /></StrictMode>);
