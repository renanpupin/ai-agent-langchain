import {MATH_DOCUMENTS} from "./math-documents.js";
import type {RetrievedMathDocument} from "./retrieve.js";

type Retriever = (query: string) => RetrievedMathDocument[] | Promise<RetrievedMathDocument[]>;

export const MAX_RETRIEVAL_ATTEMPTS = 2;

const aliases: Record<string, RegExp> = {
    "distributive-property": /\b(?:distributive|distribute|distribution|expand(?:ing)? (?:the )?(?:brackets|parentheses))\b/i,
    "commutative-property": /\b(?:commutative|commute|commutativity|swap(?:ping)? (?:the )?factors|order of factors)\b/i,
    "associative-property": /\b(?:associative|associate|associativity|grouping|regroup(?:ing)? (?:the )?factors)\b/i,
};

const stopWords = new Set([
    "a", "an", "and", "are", "can", "do", "explain", "for", "how", "i", "in",
    "is", "me", "of", "please", "tell", "the", "to", "what", "with",
]);

function reformulate(query: string, requestedIds: Set<string>): string {
    if (requestedIds.size) {
        return MATH_DOCUMENTS
            .filter(document => requestedIds.has(document.id))
            .map(document => document.keywords[0])
            .join(" ");
    }
    return (query.toLowerCase().match(/[a-z0-9]+/g) ?? [])
        .filter(term => !stopWords.has(term))
        .join(" ");
}

/**
 * Accept only actual retriever results. Explicitly identified concepts must all
 * be represented; otherwise a single deterministic reformulation is tried.
 */
export function createAgenticMathRetriever(retrieve: Retriever) {
    return async (query: string): Promise<RetrievedMathDocument[]> => {
        const requestedIds = new Set(Object.entries(aliases)
            .filter(([, pattern]) => pattern.test(query))
            .map(([id]) => id));
        const documents = new Map<string, RetrievedMathDocument>();
        let currentQuery = query;

        for (let attempt = 0; attempt < MAX_RETRIEVAL_ATTEMPTS; attempt++) {
            for (const document of await retrieve(currentQuery)) {
                if (!requestedIds.size || requestedIds.has(document.id)) {
                    if (!documents.has(document.id)) documents.set(document.id, document);
                }
            }
            const sufficient = requestedIds.size
                ? [...requestedIds].every(id => documents.has(id))
                : documents.size > 0;
            if (sufficient) return [...documents.values()].slice(0, 3);

            const nextQuery = reformulate(query, requestedIds);
            if (!nextQuery || nextQuery.toLowerCase().trim() === currentQuery.toLowerCase().trim()) break;
            currentQuery = nextQuery;
        }
        return [];
    };
}
