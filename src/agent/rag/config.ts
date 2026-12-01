import type {RunnableConfig} from "@langchain/core/runnables";

export const RAG_EVALUATION_TAG = "purpose:rag-evaluation";

/**
 * Keeps what must flow from the runtime (callbacks, tags, metadata, signal, limits)
 * and drops `configurable` (thread_id, checkpoint ids, internal graph keys) and
 * run identity, so the nested graph and model calls never touch the parent's checkpointer.
 */
export function isolateConfig(config?: RunnableConfig): RunnableConfig {
    if (!config) return {};
    const {callbacks, tags, metadata, signal, timeout, maxConcurrency} = config;
    const isolated: RunnableConfig = {};
    if (callbacks !== undefined) isolated.callbacks = callbacks;
    if (tags) isolated.tags = [...tags];
    if (metadata) isolated.metadata = {...metadata};
    if (signal) isolated.signal = signal;
    if (timeout !== undefined) isolated.timeout = timeout;
    if (maxConcurrency !== undefined) isolated.maxConcurrency = maxConcurrency;
    return isolated;
}

export function evaluationConfig(config?: RunnableConfig): RunnableConfig {
    const isolated = isolateConfig(config);
    return {
        ...isolated,
        tags: [...new Set([...(isolated.tags ?? []), RAG_EVALUATION_TAG])],
        metadata: {...isolated.metadata, purpose: "rag-evaluation"},
    };
}
