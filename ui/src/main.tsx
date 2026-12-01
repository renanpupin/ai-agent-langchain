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
    const adapter = useMemo<ChatModelAdapter>(() => ({
        async run({messages, abortSignal}) {
            setError(null);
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
                if (typeof data !== "object" || data === null || !("answer" in data) || typeof data.answer !== "string") {
                    throw new Error("Invalid response from the agent");
                }
                return {content: [{type: "text", text: data.answer}]};
            } catch (error) {
                setError(error instanceof Error ? error.message : "The request failed");
                throw error;
            }
        },
    }), []);
    const runtime = useLocalRuntime(adapter);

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
