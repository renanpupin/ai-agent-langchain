import {MATH_DOCUMENTS} from "./math-documents.js";

export function retrieveMathDocumentsByKeyword(query: string) {
    const terms = new Set(query.toLowerCase().match(/[a-z]+/g) ?? []);

    return MATH_DOCUMENTS
        .map(document => ({
            document,
            score: document.keywords.filter(keyword => terms.has(keyword)).length,
        }))
        .filter(match => match.score > 0)
        .sort((a, b) => b.score - a.score)
        .slice(0, 3)
        .map(({document}) => ({
            id: document.id,
            title: document.title,
            content: document.content,
        }));
}
