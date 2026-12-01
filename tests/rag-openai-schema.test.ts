import assert from "node:assert/strict";
import {test} from "node:test";
import {ChatOpenAI} from "@langchain/openai";
import {createModelRagEvaluator} from "../src/agent/rag/model-adapters.js";

test("OpenAI structured evaluation uses strict schemas with required nullable fields", async () => {
    let requestBody: Record<string, unknown> | undefined;
    const fetchMock: typeof fetch = async (_url, init) => {
        const body = init?.body;
        if (typeof body !== "string") throw new Error("Expected a JSON request body");
        requestBody = JSON.parse(body);
        return new Response(JSON.stringify({
            id: "local-test", object: "chat.completion", created: 0, model: "test",
            choices: [{index: 0, finish_reason: "stop", message: {
                role: "assistant",
                content: JSON.stringify({
                    assessments: [{id: "doc", relevant: true, reason: null}],
                    sufficient: true,
                    feedback: null,
                }),
            }}],
            usage: {prompt_tokens: 10, completion_tokens: 5, total_tokens: 15},
        }), {status: 200, headers: {"content-type": "application/json"}});
    };
    const model = new ChatOpenAI({
        apiKey: "local-test",
        model: "gpt-4o",
        configuration: {fetch: fetchMock},
        maxRetries: 0,
    });
    const evaluate = createModelRagEvaluator(model);
    const result = await evaluate({
        question: "Explain the property", query: "property", attempt: 1,
        documents: [{id: "doc", title: "Property", content: "Example"}], acceptedDocuments: [],
    });
    assert.deepEqual(result, {assessments: [{id: "doc", relevant: true}], sufficient: true});
    assert.ok(requestBody);
    const format = requestBody.response_format;
    assert.ok(format && typeof format === "object" && "json_schema" in format);
    const jsonSchema = format.json_schema;
    assert.ok(jsonSchema && typeof jsonSchema === "object" && "schema" in jsonSchema);
    const schema = jsonSchema.schema;
    assert.ok(schema && typeof schema === "object" && "properties" in schema && "required" in schema);
    assert.deepEqual(schema.required, ["assessments", "sufficient", "feedback"]);
    assert.ok("additionalProperties" in schema && schema.additionalProperties === false);
    const properties = schema.properties;
    assert.ok(properties && typeof properties === "object" && "assessments" in properties);
    const assessments = properties.assessments;
    assert.ok(assessments && typeof assessments === "object" && "items" in assessments);
    const items = assessments.items;
    assert.ok(items && typeof items === "object" && "required" in items && "additionalProperties" in items);
    assert.deepEqual(items.required, ["id", "relevant", "reason"]);
    assert.equal(items.additionalProperties, false);
});
