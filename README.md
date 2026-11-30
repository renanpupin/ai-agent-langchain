# LangChain AI Agent

This project explores how to build an AI agent with LangChain and TypeScript.
The agent can use a multiplication tool and carry context between messages.
The example runs a two-turn conversation: it asks for a calculation, then asks
the agent to multiply the previous result.

The project brings together these concepts:

- **Memory:** LangGraph's in-memory checkpointer stores conversation state by
  thread ID. Each example run starts a new thread, and its memory is lost when
  the process exits.
- **Tracing:** The DeepEval LangChain callback captures agent execution traces
  during evaluations, including model and tool interactions. The multiplication
  tool also adds operation metadata to the current span when tracing is active.
- **Evaluations:** DeepEval evaluates independent test cases using task
  completion, step efficiency, and plan adherence metrics. Plan adherence
  alone does not establish that the agent created a plan.

The execution report displays the thread's accumulated messages, token usage,
and estimated costs. Token prices in `src/config.ts` are placeholders and must
be updated to reflect the model's actual prices.

## Project commands

Use Node.js 22 or later. Configure the model and its credentials before running
the agent. The configured model is in `src/config.ts`; environment variables
can be supplied in a local `.env` file. DeepEval's default judge also requires
`OPENAI_API_KEY`. Real agent and evaluation calls may incur costs.

| Command | Description |
| --- | --- |
| `npm install` | Install project dependencies. |
| `npm run dev` | Run the two-turn memory example from TypeScript. |
| `npm run build` | Compile the application into `dist/`. |
| `npm start` | Run the compiled application; build it first. |
| `npm run check` | Type-check the application without emitting files. |
| `npx tsc -p tsconfig.tests.json` | Type-check the application and tests. |
| `npm test` | Test memory and thread isolation with a fake model, without API calls. |
| `npm run test:eval` | Run DeepEval against the real agent; fails when an answer or metric fails. Results can vary between runs. |
