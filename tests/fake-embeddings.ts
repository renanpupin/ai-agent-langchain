import type {EmbeddingsInterface} from "@langchain/core/embeddings";

export class FakeMathEmbeddings implements EmbeddingsInterface {
    documentCalls = 0;
    queryCalls = 0;

    async embedDocuments(documents: string[]): Promise<number[][]> {
        this.documentCalls++;
        return documents.map(document => this.vector(document));
    }

    async embedQuery(query: string): Promise<number[]> {
        this.queryCalls++;
        return this.vector(query);
    }

    private vector(text: string): number[] {
        const normalized = text.toLowerCase();
        if (normalized.includes("distributive") || normalized.includes("expand brackets")) return [1, 0, 0, 0];
        if (normalized.includes("commutative") || normalized.includes("swap factors")) return [0, 1, 0, 0];
        if (normalized.includes("associative") || normalized.includes("regroup factors")) return [0, 0, 1, 0];
        return [0, 0, 0, 1];
    }
}
