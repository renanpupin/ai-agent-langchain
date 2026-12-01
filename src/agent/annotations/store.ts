export interface Annotation {
    id: string;
    threadId: string;
    text: string;
    createdAt: string;
}

export class AnnotationStore {
    private readonly annotations = new Map<string, Map<string, Annotation>>();

    save(threadId: string, toolCallId: string, text: string): Annotation {
        const byCall = this.annotations.get(threadId) ?? new Map<string, Annotation>();
        const existing = byCall.get(toolCallId);
        if (existing) {
            if (existing.text !== text) {
                throw new Error("An annotation call cannot be replayed with different content");
            }
            return existing;
        }

        const annotation: Annotation = {
            id: toolCallId,
            threadId,
            text,
            createdAt: new Date().toISOString(),
        };
        byCall.set(toolCallId, annotation);
        this.annotations.set(threadId, byCall);
        return annotation;
    }

    get(threadId: string, toolCallId: string): Annotation | undefined {
        const annotation = this.annotations.get(threadId)?.get(toolCallId);
        return annotation ? {...annotation} : undefined;
    }

    list(threadId: string): Annotation[] {
        return [...(this.annotations.get(threadId)?.values() ?? [])].map(annotation => ({...annotation}));
    }
}

export const annotationStore = new AnnotationStore();
