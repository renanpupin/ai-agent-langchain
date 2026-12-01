# Bounded retrieval and reformulation

The opt-in `retrieve_math_agentically` tool searches the local keyword index,
evaluates coverage and, if needed, searches once more with a reformulated query.
The existing keyword, embedding and LanceDB tools remain unchanged, so their
behavior can be compared directly.

For recognized descriptions of the distributive, commutative or associative
property, the evaluator requires a retrieved document for each recognized
property, discards unrelated results, and deduplicates results from the two
attempts. For other queries, any retrieved document is considered sufficient.
This is a deterministic coverage heuristic, not a model-based relevance judge
or a guarantee that the question is fully answered. Unsupported wording and
mixed questions can be misclassified.

If coverage is insufficient, the tool uses canonical property keywords for
recognized phrases, or removes common question words for other queries. It
skips empty or unchanged reformulations and makes at most two keyword searches.
It does not use a model or embeddings for this evaluation, switch backends, or
retry errors. If coverage is still incomplete, it returns the no-match message
rather than presenting a partial set as complete. No-match therefore means
no usable complete set was returned, not that no related document exists.

The agent can choose this tool when the user requests agentic RAG or an
evaluated retry. Its returned documents appear in the chat's source list.
`node --import tsx --test tests/agentic-rag.test.ts` exercises the bound,
coverage, reformulation, and agent integration without external services.
