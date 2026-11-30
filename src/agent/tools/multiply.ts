import {tool} from "langchain";
import * as z from "zod";
import {updateCurrentSpan} from "deepeval/tracing";

const multiplySchema = z.object({
    result: z.object({a: z.number(), b: z.number()}).describe("The result of the calculation"),
});

export const multiplyTool = tool(
    (input) => {
        updateCurrentSpan({
            metadata: {operation: "multiply"},
        });

        return input.result.a * input.result.b;
    },
    {
        name: "multiply",
        description: "Multiply two numbers.",
        schema: multiplySchema,
    },
);
