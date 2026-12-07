import assert from "node:assert/strict";
import {randomUUID} from "node:crypto";
import {mkdir, rm, symlink, writeFile} from "node:fs/promises";
import {join} from "node:path";
import {test} from "node:test";
import {invokeReviewedTool} from "./reviewed-tool-runner.js";
import {AIMessage, type BaseMessage} from "@langchain/core/messages";
import {FakeListChatModel} from "@langchain/core/utils/testing";
import {MemorySaver} from "@langchain/langgraph";
import {createAgent} from "langchain";
import {createMathAgent} from "../src/agent/create-agent.js";
import type {MathAgent} from "../src/agent/create-agent.js";
import {AnnotationStore} from "../src/agent/annotations/store.js";
import {loadDocumentChunks, splitDocument} from "../src/agent/knowledge/document-ingestion.js";
import {createDocumentRetriever, indexDocuments} from "../src/agent/knowledge/document-index.js";
import {createRetrieveDocumentsTool} from "../src/agent/tools/retrieve-documents.js";
import {createReviewedDocumentSearch, createReviewedRetrievalTool} from "../src/agent/tools/retrieve-math-with-review.js";
import {createRagWorkflow} from "../src/agent/rag/workflow.js";
import {createRetrievalSources} from "../src/server/retrieval-sources.js";
import {createChatHandlers} from "../src/server/chat-handlers.js";
import {createChatServer} from "../src/server/api.js";
import {FakeMathEmbeddings} from "./fake-embeddings.js";
import {DocumentIndexError} from "../src/agent/knowledge/document-errors.js";
import {safeErrorDiagnostic} from "../src/reporting/safe-error.js";
import {RagWorkflowError} from "../src/agent/rag/types.js";

test("loads UTF-8 text recursively, splits with overlap and skips symlinks and other formats", async t => {
    const root = `.test-documents-${randomUUID()}`;
    t.after(() => rm(root, {recursive: true, force: true}));
    await mkdir(join(root, "nested"), {recursive: true});
    await writeFile(join(root, "nested", "guide.md"), `${"😀".repeat(1000)}${"x".repeat(300)}`);
    await writeFile(join(root, "ignored.pdf"), "not parsed");
    await symlink("nested", join(root, "link"));
    const chunks = await loadDocumentChunks(root);
    assert.deepEqual(chunks.map(chunk => chunk.title), ["nested/guide.md — trecho 1", "nested/guide.md — trecho 2"]);
    assert.equal(Array.from(chunks[0].content).length, 1000);
    assert.equal(Array.from(chunks[1].content).length, 500);
    assert.equal(chunks[1].content, `${"😀".repeat(200)}${"x".repeat(300)}`);
    assert.throws(() => splitDocument("x", 10, 10), /Invalid/);
    await writeFile(join(root, "bad.txt"), Buffer.from([0xff]));
    await assert.rejects(loadDocumentChunks(root));
});

test("persistent index updates atomically, reuses vectors and prevents mismatched models", async t => {
    const root = `.test-documents-${randomUUID()}`;
    const input = join(root, "input");
    const db = join(root, "db");
    t.after(() => rm(root, {recursive: true, force: true}));
    await mkdir(input, {recursive: true});
    await writeFile(join(input, "math.txt"), "The distributive property expands brackets.");
    const embeddings = new FakeMathEmbeddings();
    const retrieve = createDocumentRetriever(embeddings, db, "fake-v1");
    assert.deepEqual(await retrieve("expand brackets"), []);
    assert.deepEqual(await indexDocuments(input, db, embeddings, "fake-v1"), {chunks: 1});
    const first = await retrieve("expand brackets");
    assert.equal(first[0].source, "math.txt");
    assert.equal(first[0].title, "math.txt — trecho 1");
    const reopenedEmbeddings = new FakeMathEmbeddings();
    assert.equal((await createDocumentRetriever(reopenedEmbeddings, db, "fake-v1")("expand brackets"))[0].id, first[0].id);
    assert.equal(reopenedEmbeddings.documentCalls, 0);
    assert.deepEqual(await retrieve("prime number"), []);
    const sources = createRetrievalSources();
    assert.equal(await createRetrieveDocumentsTool(embeddings, db, "fake-v1").invoke(
        {query: "prime number"}, {callbacks: sources.callbacks},
    ), "No matching ingested documents found.");
    assert.deepEqual(sources.getSources(), []);
    await indexDocuments(input, db, embeddings, "fake-v1");
    assert.equal(embeddings.documentCalls, 1);
    await assert.rejects(createDocumentRetriever(embeddings, db, "other")("anything"), /reindex/);
    await writeFile(join(input, "math.txt"), "The commutative property swaps factors.");
    class BrokenEmbeddings extends FakeMathEmbeddings {
        override async embedDocuments(): Promise<number[][]> { throw new Error("failed"); }
    }
    await assert.rejects(indexDocuments(input, db, new BrokenEmbeddings(), "fake-v1"), /document embeddings/);
    assert.equal((await retrieve("expand brackets"))[0].id, first[0].id);
    await indexDocuments(input, db, embeddings, "fake-v1");
    assert.equal((await retrieve("swap factors"))[0].source, "math.txt");
    assert.deepEqual(await retrieve("expand brackets"), []);
    await rm(join(input, "math.txt"));
    await indexDocuments(input, db, embeddings, "fake-v1");
    assert.deepEqual(await retrieve("swap factors"), []);
});

test("document index failures report safe stages without exposing error contents", async t => {
    const root = `.test-documents-${randomUUID()}`;
    const input = join(root, "input");
    const db = join(root, "db");
    t.after(() => rm(root, {recursive: true, force: true}));
    await mkdir(input, {recursive: true});
    await writeFile(join(input, "guide.md"), "The distributive property expands brackets.");
    const embeddings = new FakeMathEmbeddings();
    await indexDocuments(input, db, embeddings, "fake-v1");
    class BrokenQueryEmbeddings extends FakeMathEmbeddings {
        override async embedQuery(): Promise<number[]> { throw new Error("secret-user@example.com secret-path"); }
    }
    const cases = [
        {retrieve: createDocumentRetriever(embeddings, db, "wrong"), stage: "embedding_model_mismatch"},
        {retrieve: createDocumentRetriever(new BrokenQueryEmbeddings(), db, "fake-v1"), stage: "embed_query"},
    ] as const;
    for (const {retrieve, stage} of cases) {
        await assert.rejects(retrieve("private query"), error => {
            assert.ok(error instanceof DocumentIndexError);
            assert.equal(error.stage, stage);
            const nested = new RagWorkflowError("search", "secret-user@example.com", {cause: error});
            assert.deepEqual(safeErrorDiagnostic(nested), {category: "document_index", stage, ragStep: "search"});
            assert.doesNotMatch(JSON.stringify(safeErrorDiagnostic(nested)), /secret|private/);
            return true;
        });
    }
    await writeFile(join(db, "document-index.json"), "secret-invalid-manifest");
    await assert.rejects(createDocumentRetriever(embeddings, db, "fake-v1")("private query"), error => {
        assert.ok(error instanceof DocumentIndexError);
        assert.equal(error.stage, "validate_manifest");
        return true;
    });
    await assert.rejects(indexDocuments(join(root, "missing"), db, embeddings, "fake-v1"), error => {
        assert.ok(error instanceof DocumentIndexError);
        assert.equal(error.stage, "load_documents");
        return true;
    });
});

test("API exposes a safe diagnostic and reference for a real reviewed retrieval index failure", async t => {
            const root = `.test-documents-${randomUUID()}`;
            const input = join(root, "input");
            const db = join(root, "db");
            t.after(() => rm(root, {recursive: true, force: true}));
            await mkdir(input, {recursive: true});
            await writeFile(join(input, "guide.md"), "The distributive property expands brackets.");
            const embeddings = new FakeMathEmbeddings();
            await indexDocuments(input, db, embeddings, "fake-v1");
            const workflow = createRagWorkflow({
                search: createReviewedDocumentSearch(createDocumentRetriever(embeddings, db, "wrong")),
                evaluate: () => { throw new Error("unexpected evaluation"); },
                reformulate: () => "unused",
            });
            class Model extends FakeListChatModel {
                override bindTools(): this { return this; }
                override async _generate() {
                    const message = new AIMessage({content: "", tool_calls: [{
                        name: "retrieve_math_with_review", args: {query: "expand brackets"},
                        id: "index-error", type: "tool_call",
                    }]});
                    return {generations: [{message, text: message.text}]};
                }
            }
            const agent = createAgent({
                model: new Model({responses: ["unused"]}),
                tools: [createReviewedRetrievalTool(async () => workflow)], checkpointer: new MemorySaver(),
            }) as unknown as MathAgent;
            const handlers = createChatHandlers(agent, new AnnotationStore());
            const server = createChatServer(handlers.chat, handlers.review);
            t.after(() => server.close());
            const request = (url: string, payload: object) =>
                server.inject({method: "POST", url, headers: {host: "localhost"}, payload});
            const {sessionId} = (await request("/api/sessions", {})).json();
            const original = console.error;
            const logs: string[] = [];
            console.error = (...args: unknown[]) => { logs.push(args.join(" ")); };
            try {
                const response = await request("/api/chat", {sessionId, message: "expand brackets"});
                assert.equal(response.statusCode, 500);
                const body = response.json();
                assert.equal(body.code, "document_index");
                assert.equal(body.stage, "embedding_model_mismatch");
                assert.match(body.error, /reindex/i);
                assert.match(body.reference, /^[0-9a-f-]{36}$/);
                const event = logs.map(log => JSON.parse(log)).find(log => log.event === "agent.request_failed");
                assert.deepEqual(event, {
                    event: "agent.request_failed", operation: "chat", reference: body.reference,
                    category: "document_index", stage: "embedding_model_mismatch", ragStep: "search",
                });
                assert.doesNotMatch(JSON.stringify({body, logs}), /expand brackets|guide\.md|fake-v1|wrong/);
            } finally {
                console.error = original;
            }
});

test("agent tool returns actual document chunks and exposes their source in callbacks", async t => {
    const root = `.test-documents-${randomUUID()}`;
    const input = join(root, "input");
    const db = join(root, "db");
    t.after(() => rm(root, {recursive: true, force: true}));
    await mkdir(input, {recursive: true});
    await writeFile(join(input, "guide.md"), "The distributive property expands brackets.");
    const embeddings = new FakeMathEmbeddings();
    await indexDocuments(input, db, embeddings, "fake-v1");
    class Model extends FakeListChatModel {
        calls = 0;
        override bindTools(): this { return this; }
        override async _generate() {
            const message = ++this.calls === 1
                ? new AIMessage({content: "", tool_calls: [{name: "retrieve_documents", args: {query: "expand brackets"}, id: "call", type: "tool_call"}]})
                : new AIMessage("Answer based on guide.");
            return {generations: [{message, text: message.text}]};
        }
    }
    const sources = createRetrievalSources();
    const agent = createMathAgent(new Model({responses: ["unused"]}), embeddings, {path: db, embeddingModelId: "fake-v1"});
    const result = await agent.invoke({messages: [{role: "user", content: "Search my files"}]}, {
        callbacks: sources.callbacks, configurable: {thread_id: "document-test"},
    });
    const toolMessage = result.messages.find(message => message.getType() === "tool");
    assert.match(String(toolMessage?.content), /distributive property/);
    assert.deepEqual(sources.getSources(), [{id: JSON.parse(String(toolMessage?.content))[0].id, title: "guide.md — trecho 1"}]);
});

test("reviewed RAG searches ingested documents, exposes only accepted sources and falls back explicitly", async t => {
    const root = `.test-documents-${randomUUID()}`;
    const input = join(root, "input");
    const db = join(root, "db");
    t.after(() => rm(root, {recursive: true, force: true}));
    await mkdir(input, {recursive: true});
    const embeddings = new FakeMathEmbeddings();
    const search = createReviewedDocumentSearch(createDocumentRetriever(embeddings, db, "fake-v1"));
    assert.equal((await search("distributive"))[0].id, "distributive-property");
    assert.equal(embeddings.queryCalls, 0);
    assert.equal((await createReviewedDocumentSearch()("distributive"))[0].id, "distributive-property");
    await writeFile(join(input, "guide.md"), "The distributive property expands brackets.");
    await indexDocuments(input, db, embeddings, "fake-v1");
    assert.equal((await search("commutative"))[0].id, "commutative-property");
    const workflow = createRagWorkflow({
        search,
        evaluate: ({documents}) => ({
            assessments: documents.map(document => ({id: document.id, relevant: true})),
            sufficient: true,
        }),
        reformulate: () => { throw new Error("unexpected reformulation"); },
    });

    const sources = createRetrievalSources();
    const result = JSON.parse(await invokeReviewedTool(
        createReviewedRetrievalTool(async () => workflow), "expand brackets", sources.callbacks));
    assert.equal(result.documents[0].source, "guide.md");
    assert.deepEqual(sources.getSources(), [{id: result.documents[0].id, title: "guide.md — trecho 1"}]);
    const mismatch = createReviewedDocumentSearch(createDocumentRetriever(embeddings, db, "other"));
    await assert.rejects(async () => mismatch("distributive"), /reindex/);
    const failing = createReviewedDocumentSearch(async () => { throw new Error("embedding failed"); });
    await assert.rejects(async () => failing("distributive"), /embedding failed/);
});

for (const decision of ["approve", "reject"] as const) {
        test(`ingested partial evidence is reviewed before ${decision}, with correct source handling`, async t => {
            const root = `.test-documents-${randomUUID()}`;
            const input = join(root, "input");
            const db = join(root, "db");
            t.after(() => rm(root, {recursive: true, force: true}));
            await mkdir(input, {recursive: true});
            const content = "The distributive property expands brackets.";
            await writeFile(join(input, "guide.md"), content);
            const embeddings = new FakeMathEmbeddings();
            await indexDocuments(input, db, embeddings, "fake-v1");
            const search = createReviewedDocumentSearch(createDocumentRetriever(embeddings, db, "fake-v1"));
            const indexed = await search("expand brackets");
            assert.equal(indexed[0].chunk, 1);
            let searches = 0;
            const workflow = createRagWorkflow({
                search: async (query, config) => {
                    searches++;
                    return search(query, config);
                },
                evaluate: ({documents}) => ({
                    assessments: documents.map(({id}) => ({id, relevant: true})),
                    sufficient: false,
                }),
                reformulate: () => { throw new Error("unexpected reformulation"); },
            }, {maxSearches: 1});
            class Model extends FakeListChatModel {
                inputs: BaseMessage[][] = [];
                override bindTools(): this { return this; }
                override async _generate(...args: Parameters<FakeListChatModel["_generate"]>) {
                    this.inputs.push(args[0]);
                    const message = this.inputs.length === 1
                        ? new AIMessage({content: "", tool_calls: [{
                            name: "retrieve_math_with_review", args: {query: "expand brackets"},
                            id: "document-review", type: "tool_call",
                        }]})
                        : new AIMessage("This evidence is sufficient.");
                    return {generations: [{message, text: message.text}]};
                }
            }
            const model = new Model({responses: ["unused"]});
            const agent = createAgent({
                model, tools: [createReviewedRetrievalTool(async () => workflow)], checkpointer: new MemorySaver(),
            }) as unknown as MathAgent;
            const handlers = createChatHandlers(agent, new AnnotationStore());
            const server = createChatServer(handlers.chat, handlers.review);
            t.after(() => server.close());
            const request = (url: string, payload: object) =>
                server.inject({method: "POST", url, headers: {host: "localhost"}, payload});
            const {sessionId} = (await request("/api/sessions", {})).json();
            const pending = await request("/api/chat", {sessionId, message: "expand brackets"});
            assert.equal(pending.statusCode, 200);
            const {approval, answer, sources} = pending.json();
            assert.equal(answer, undefined);
            assert.equal(sources, undefined);
            assert.equal(approval.args.status, "partial");
            assert.deepEqual(approval.args.documents, [{
                id: indexed[0].id, title: "guide.md — trecho 1", content, source: "guide.md", chunk: 1,
            }]);
            assert.equal(searches, 1);
            assert.equal(model.inputs.length, 1);
            const reviewed = await request("/api/review", {sessionId, approvalId: approval.approvalId, decision});
            assert.equal(reviewed.statusCode, 200);
            assert.equal(searches, 1);
            assert.doesNotMatch(reviewed.json().answer, /This evidence is sufficient/);
            const toolMessage = model.inputs[1].find(message => message.getType() === "tool");
            assert.ok(toolMessage);
            const toolResult = JSON.parse(String(toolMessage.content));
            assert.equal(toolResult.status, "partial");
            if (decision === "approve") {
                assert.equal(toolResult.documents[0].content, content);
                assert.equal(toolResult.documents[0].chunk, 1);
                assert.deepEqual(reviewed.json().sources, [{id: indexed[0].id, title: "guide.md — trecho 1"}]);
            } else {
                assert.deepEqual(toolResult.documents, []);
                assert.equal(reviewed.json().sources, undefined);
                assert.match(reviewed.json().answer, /rejected/i);
            }
        });
}
