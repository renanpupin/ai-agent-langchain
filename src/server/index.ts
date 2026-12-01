import "dotenv/config";

import {agent} from "../agent/agent.js";
import {ask} from "../agent/conversation.js";
import {getAgentAnswer} from "./agent-response.js";
import {createChatServer} from "./api.js";

const server = createChatServer(async (message, sessionId) => {
    const result = await ask(agent, message, sessionId);
    return getAgentAnswer(result.messages);
});

await server.listen({port: 3001, host: "127.0.0.1"});
console.log("Agent API listening at http://127.0.0.1:3001");
