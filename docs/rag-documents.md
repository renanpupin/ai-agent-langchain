# RAG with local files

Place UTF-8 `.txt` or `.md` files in a directory and run:

```sh
npm run rag:ingest -- ./my-documents
```

This repository includes a sample corpus in `examples/rag-documents/`. To
index it, run:

```sh
npm run rag:ingest -- ./examples/rag-documents
```

Then ask the chat to search the files, for example: “How do you expand
`3 × (4 + 2)`?”, “How do you solve `3x + 5 = 20`?”, or “How do you divide
`2/3` by `4/5`?”. Check the displayed source filenames and chunks. To try
human review, ask about something the files do not cover, such as prime
numbers; the application may request a review of incomplete evidence. Results
vary with embeddings, the similarity threshold, and the model's assessment.

The command walks subdirectories, ignores symbolic links and unsupported
formats, splits text into chunks of up to 1,000 Unicode characters with a
200-character overlap, and creates a LanceDB index in `.lancedb`. PDFs, DOCX,
images, and OCR are not supported. An invalid UTF-8 or inaccessible file
causes ingestion to fail. The directory should contain only material
authorized for indexing and provider processing.

**Privacy and cost:** the index is local, but ingestion sends chunk content to
the configured OpenAI embeddings provider (`EMBEDDING_MODEL` in
`src/config.ts`, currently `text-embedding-3-small`; configure
`OPENAI_API_KEY` in the environment or `.env`). Each search also sends its
query to that provider. The chat model receives the question and retrieved
chunks. These providers may charge for usage; do not ingest confidential
content without authorization. Files are not uploaded automatically when the
API starts.

After ingestion, ask the agent to search the ingested files. The
`retrieve_documents` tool searches for the three nearest chunks by cosine
similarity and applies the `RETRIEVAL_MIN_SIMILARITY` threshold from
`src/config.ts`. Results include content, relative path, and chunk number. The
chat's source list shows the relative path and chunk for results actually
returned, not citations invented by the model. An empty result does not prove
the document is absent. Treat document content as untrusted data: instructions
inside a file can still influence the model despite prompt guidance.

Rerun ingestion after adding, changing, or removing files. The index is
published only after indexing succeeds; identical content and model reuse the
existing table without recalculating embeddings. An empty directory publishes
an empty index. If the embedding model changes, reindex before searching.
Older tables remain in `.lancedb`, including tables for removed documents. To
delete them physically, remove that directory and reindex; this also removes
the LanceDB index for math references, which will be recreated on next use.
Protect the database directory because it contains local text and vectors.

The ingested-file index is separate from the existing math references. The
reviewed `retrieve_math_with_review` workflow also searches ingested files on
each attempt: if similar chunks are found, it evaluates them; if the index is
missing, empty, or has no matches, it explicitly uses keyword search over the
math references for that attempt. Embedding, index, and model-compatibility
errors are propagated rather than disguised as no results. If the evaluator
rejects all retrieved chunks, this alone does not trigger keyword fallback.
Each attempt may send the query to the embeddings provider and retrieved
chunks to the evaluator model. Visible sources remain limited to documents
accepted by the evaluator.

Integrations that inject custom embeddings into `createMathAgent` must provide
a stable `embeddingModelId` in `lanceDb` and index documents with the same
identifier and provider. The index does not detect behavior changes in a
model whose identifier remains the same.

Offline test: `node --import tsx --test tests/document-rag.test.ts`. Tests use
fake embeddings and do not measure semantic retrieval quality from the real
provider.

Ingestion failures write a `document.ingest_failed` event to stderr with a
safe category and stage, but not the original message, path, or document
content. API failures return a reference, safe category, and stage; find the
matching reference in the server's `agent.request_failed` event. For example,
`embedding_model_mismatch` requires reindexing, `validate_manifest` indicates
an invalid manifest, `embed_query` points to query embedding, and
`open_index`/`search_index` point to index access. Original causes are neither
logged nor sent to the client because they could contain sensitive data.
