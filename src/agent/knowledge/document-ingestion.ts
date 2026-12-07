import {createHash} from "node:crypto";
import {readdir, readFile} from "node:fs/promises";
import {extname, relative, resolve, sep} from "node:path";

export type DocumentChunk = {id: string; title: string; content: string; source: string; chunk: number};

export const CHUNK_SIZE = 1000;
export const CHUNK_OVERLAP = 200;

export function splitDocument(text: string, size = CHUNK_SIZE, overlap = CHUNK_OVERLAP): string[] {
    if (!Number.isInteger(size) || !Number.isInteger(overlap) || size <= 0 || overlap < 0 || overlap >= size) {
        throw new Error("Invalid chunk size or overlap");
    }
    const characters = Array.from(text);
    const chunks: string[] = [];
    for (let start = 0; start < characters.length; start += size - overlap) {
        const content = characters.slice(start, start + size).join("").trim();
        if (content) chunks.push(content);
        if (start + size >= characters.length) break;
    }
    return chunks;
}

export async function loadDocumentChunks(directory: string): Promise<DocumentChunk[]> {
    const root = resolve(directory);
    const files: string[] = [];
    async function visit(path: string): Promise<void> {
        const entries = await readdir(path, {withFileTypes: true});
        for (const entry of entries) {
            const child = resolve(path, entry.name);
            if (entry.isDirectory()) await visit(child);
            else if (entry.isFile() && [".md", ".txt"].includes(extname(entry.name).toLowerCase())) files.push(child);
        }
    }
    await visit(root);
    files.sort();
    const chunks: DocumentChunk[] = [];
    for (const file of files) {
        const source = relative(root, file).split(sep).join("/");
        const text = new TextDecoder("utf-8", {fatal: true}).decode(await readFile(file));
        for (const [index, content] of splitDocument(text).entries()) {
            const chunk = index + 1;
            const id = createHash("sha256").update(JSON.stringify([source, chunk, content])).digest("hex");
            chunks.push({id, title: `${source} — trecho ${chunk}`, content, source, chunk});
        }
    }
    return chunks;
}
