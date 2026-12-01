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
    toolName: string;
    args: {annotation: string};
    description: string;
};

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
    const [reviewResult, setReviewResult] = useState<string | null>(null);
    const [reviewing, setReviewing] = useState(false);
    const adapter = useMemo<ChatModelAdapter>(() => ({
        async run({messages, abortSignal}) {
            setError(null);
            setApproval(null);
            setReviewResult(null);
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
                    return {content: [{type: "text", text: data.answer}]};
                }
                if ("approval" in data && isApproval(data.approval)) {
                    setApproval(data.approval);
                    return {content: [{type: "text", text: "This annotation is waiting for your approval."}]};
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
            if ("answer" in data && typeof data.answer === "string") {
                setApproval(null);
                setReviewResult(data.answer);
            } else if ("partial" in data && isPartialReview(data.partial)) {
                setApproval(null);
                setReviewResult(data.partial.message);
            } else if ("approval" in data && isApproval(data.approval)) {
                setApproval(data.approval);
                setReviewResult(null);
            } else {
                throw new Error("Invalid response from approval");
            }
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
                                    <blockquote>{approval.args.annotation}</blockquote>
                                    <div className="approval-actions">
                                        <button disabled={reviewing} onClick={() => void decideApproval("reject")}>
                                            Reject
                                        </button>
                                        <button disabled={reviewing} onClick={() => void decideApproval("approve")}>
                                            {reviewing ? "Processing..." : "Approve and save"}
                                        </button>
                                    </div>
                                </section>
                            )}
                            {reviewResult && <p className="review-result" role="status">{reviewResult}</p>}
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
    return "approvalId" in value && typeof value.approvalId === "string"
        && "toolName" in value && value.toolName === "save_annotation"
        && "description" in value && typeof value.description === "string"
        && "args" in value && typeof value.args === "object" && value.args !== null
        && "annotation" in value.args && typeof value.args.annotation === "string";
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
