import {tool} from "langchain";
import * as z from "zod";
import {updateCurrentSpan} from "deepeval/tracing";

import {MAX_MULTIPLICAND} from "../guardrails.js";

const multiplicand = z.number().finite().min(-MAX_MULTIPLICAND).max(MAX_MULTIPLICAND);
const multiplySchema = z.object({
    result: z.object({a: multiplicand, b: multiplicand}).describe("The numbers to multiply"),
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
        description: `Multiply two finite numbers between -${MAX_MULTIPLICAND} and ${MAX_MULTIPLICAND}.`,
        schema: multiplySchema,
    },
);
