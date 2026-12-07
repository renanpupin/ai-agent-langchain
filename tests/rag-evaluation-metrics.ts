import type {RagDocument} from "../src/agent/rag/types.js";

/** Set-based metrics; undefined recall means there is no relevant reference document. */
export function scoreRetrieval(actualIds: string[], relevantIds: string[]) {
    const actual = new Set(actualIds);
    const relevant = new Set(relevantIds);
    const hits = [...actual].filter(id => relevant.has(id)).length;
    return {
        precision: actual.size ? hits / actual.size : 1,
        recall: relevant.size ? hits / relevant.size : undefined,
    };
}

/**
 * Exact, case-insensitive substring checks, not semantic entailment.
 * Each claim must occur in a single returned document.
 */
export function scoreClaims(claims: string[], documents: RagDocument[]) {
    if (!claims.length) return undefined;
    const normalize = (text: string) => text.toLowerCase().replace(/\s+/g, " ").trim();
    const supported = claims.filter(claim =>
        normalize(claim) !== "" && documents.some(document => normalize(document.content).includes(normalize(claim))),
    ).length;
    return supported / claims.length;
}

export function scoreAnswerCoverage(answer: string, expectedClaims: string[]) {
    if (!expectedClaims.length) return undefined;
    const normalize = (text: string) => text.toLowerCase().replace(/\s+/g, " ").trim();
    const normalized = normalize(answer);
    return expectedClaims.filter(claim => normalize(claim) !== "" && normalized.includes(normalize(claim))).length / expectedClaims.length;
}
