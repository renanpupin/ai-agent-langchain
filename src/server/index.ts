import "dotenv/config";

import {agent} from "../agent/agent.js";
import {annotationStore} from "../agent/annotations/store.js";
import {createChatServer} from "./api.js";
import {createChatHandlers} from "./chat-handlers.js";

const {chat, review} = createChatHandlers(agent, annotationStore);
const server = createChatServer(chat, review);

await server.listen({port: 3001, host: "127.0.0.1"});
console.log("Agent API listening at http://127.0.0.1:3001");
