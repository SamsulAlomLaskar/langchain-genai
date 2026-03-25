import "dotenv/config";
import readline from "readline";
import chalk from "chalk";
import { InferenceClient, setLogger } from "@huggingface/inference";
import { ChatPromptTemplate, MessagesPlaceholder } from "@langchain/core/prompts";
import { RunnableLambda, RunnableWithMessageHistory } from "@langchain/core/runnables";
import { InMemoryChatMessageHistory } from "@langchain/core/chat_history";

setLogger({
  log: () => {},
  info: () => {},
  debug: () => {},
  warn: console.warn.bind(console),
  error: console.error.bind(console),
});

const HF_MODEL = "meta-llama/Llama-3.1-8B-Instruct";

function messageContentToString(content) {
  if (typeof content === "string") return content;
  if (Array.isArray(content)) {
    return content
      .map((c) => (typeof c === "string" ? c : c?.text ?? ""))
      .join("");
  }
  return String(content ?? "");
}

function langchainMessagesToChatPayload(messages) {
  const out = [];
  for (const m of messages) {
    const t = m._getType();
    const text = messageContentToString(m.content);
    if (t === "human") out.push({ role: "user", content: text });
    else if (t === "ai") out.push({ role: "assistant", content: text });
    else if (t === "system") out.push({ role: "system", content: text });
  }
  return out;
}

const HF_TOKEN =
  process.env.HUGGING_FACE_KEY ||
  process.env.HUGGINGFACEHUB_API_TOKEN ||
  "";

if (!HF_TOKEN) {
  console.log(chalk.red("No HF token found in .env file."));
  console.log(chalk.cyan("Add HUGGING_FACE_KEY=hf_xxx to your .env file."));
  process.exit(1);
}

const divider = (char = "─", length = 55) =>
  console.log(chalk.gray(char.repeat(length)));

function printHeader() {
  console.clear();
  divider("═");
  console.log(chalk.bold.cyan("  🤖 LangChain + HuggingFace Chatbot"));
  console.log(chalk.gray("  Model : Llama-3.1-8B-Instruct"));
  console.log(chalk.gray("  Type  : 'exit' to quit  |  'clear' to reset  |  'help' for commands"));
  divider("═");
  console.log();
}

function wordWrap(text, maxLen = 45) {
  const words = text.split(" ");
  const lines = [];
  let line = "";
  for (const word of words) {
    if ((line + word).length > maxLen) {
      if (line) lines.push(line.trim());
      line = word + " ";
    } else {
      line += word + " ";
    }
  }
  if (line.trim()) lines.push(line.trim());
  return lines;
}

function printUser(text) {
  const lines = wordWrap(text, 45);
  for (const l of lines) {
    const pad = Math.max(0, 54 - l.length);
    console.log(" ".repeat(pad) + chalk.bold.blue(l));
  }
  console.log(" ".repeat(51) + chalk.dim.gray("You"));
  console.log();
}

function printBot(text) {
  const lines = wordWrap(text, 50);
  for (const l of lines) {
    console.log("  " + chalk.yellow(l));
  }
  console.log("  " + chalk.dim.gray("🤖 Bot"));
  console.log();
}

const printError   = (t) => console.log("\n  " + chalk.red(`⚠️  ${t}`) + "\n");
const printSuccess = (t) => console.log("  " + chalk.green(`✅ ${t}`));
const printInfo    = (t) => console.log("  " + chalk.cyan(`ℹ️  ${t}`));
const printStatus  = (t) => process.stdout.write("  " + chalk.magenta(`⏳ ${t}\r`));
const clearStatus  = ()  => process.stdout.write(" ".repeat(50) + "\r");

// **************************** Memory ****************************
const store = {};

function getSessionHistory(sessionId) {
  if (!store[sessionId]) {
    store[sessionId] = new InMemoryChatMessageHistory();
  }
  return store[sessionId];
}

// **************************** Build Chatbot ****************************
async function buildChatbot() {
  printStatus("Loading model, please wait...");

  const hf = new InferenceClient(HF_TOKEN);

  const llm = RunnableLambda.from(async (promptValue) => {
    const messages = promptValue.toChatMessages();
    const payload = langchainMessagesToChatPayload(messages);
    const result = await hf.chatCompletion({
      model: HF_MODEL,
      messages: payload,
      max_tokens: 512,
      temperature: 0.6,
    });
    const text = result.choices?.[0]?.message?.content;
    if (typeof text !== "string") {
      throw new Error("Unexpected chat completion response from Hugging Face.");
    }
    return text;
  });

  const prompt = ChatPromptTemplate.fromMessages([
    ["system", "You are a helpful, friendly AI assistant. Be concise and clear."],
    new MessagesPlaceholder("history"),
    ["human", "{input}"],
  ]);

  const chain = prompt.pipe(llm);

  // Wrap chain with memory
  const chatWithMemory = new RunnableWithMessageHistory({
    runnable: chain,
    getMessageHistory: getSessionHistory,
    inputMessagesKey: "input",
    historyMessagesKey: "history",
  });

  clearStatus();
  printSuccess("Model loaded: Llama-3.1-8B-Instruct");
  return chatWithMemory;
}

// **************************** Commands ****************************
async function showMemory() {
  divider();
  console.log(chalk.bold("  📝 Chat Memory"));
  divider();
  const session = store["main_session"];
  if (!session) {
    printInfo("No messages in memory yet.");
  } else {
    const messages = await session.getMessages();
    if (messages.length === 0) {
      printInfo("No messages in memory yet.");
    } else {
      messages.forEach((msg, i) => {
        const isHuman = msg._getType() === "human";
        const role    = isHuman ? chalk.blue("You") : chalk.yellow("Bot");
        const raw = messageContentToString(msg.content);
        const preview = raw.length > 60 ? raw.slice(0, 60) + "..." : raw;
        console.log(`  ${chalk.gray(i + 1 + ".")} ${role}: ${preview}`);
      });
    }
  }
  divider();
  console.log();
}

function showHelp() {
  divider();
  console.log(chalk.bold("  📖 Commands"));
  divider();
  const cmds = [
    ["exit / quit / bye", "Exit the chatbot"],
    ["clear",             "Clear chat history & screen"],
    ["memory",            "Show stored conversation memory"],
    ["help",              "Show this help message"],
  ];
  for (const [cmd, desc] of cmds) {
    console.log(`  ${chalk.cyan(cmd.padEnd(22))} ${chalk.gray(desc)}`);
  }
  divider();
  console.log();
}

// **************************** Main Loop ****************************
async function main() {
  printHeader();
  printSuccess(`HF token loaded from .env file.`);
  console.log();

  const chatbot = await buildChatbot();
  const config  = { configurable: { sessionId: "main_session" } };

  console.log();
  divider();
  console.log(chalk.bold("  💬 Chat started! Type 'help' for commands."));
  divider();
  console.log();

  // readline mirrors Python's input()
  const rl = readline.createInterface({
    input: process.stdin,
    output: process.stdout,
  });

  // Prompt helper — wraps rl.question in a Promise
  const ask = (prompt) =>
    new Promise((resolve) => rl.question(prompt, resolve));

  // Handle Ctrl+C gracefully
  rl.on("SIGINT", () => {
    console.log(`\n\n  ${chalk.yellow("👋 Goodbye!")}\n`);
    process.exit(0);
  });

  // Main loop
  while (true) {
    const userInput = (await ask(chalk.bold.cyan("  You › "))).trim();

    if (!userInput) continue;

    // * Commands
    if (["exit", "quit", "bye"].includes(userInput.toLowerCase())) {
      console.log(`\n  ${chalk.yellow("👋 Goodbye!")}\n`);
      rl.close();
      break;
    }

    if (userInput.toLowerCase() === "clear") {
      if (store["main_session"]) await store["main_session"].clear();
      printHeader();
      printInfo("Chat history cleared.");
      console.log();
      continue;
    }

    if (userInput.toLowerCase() === "memory") {
      await showMemory();
      continue;
    }

    if (userInput.toLowerCase() === "help") {
      showHelp();
      continue;
    }

    // * Send to bot
    console.log();
    printUser(userInput);
    printStatus("Bot is thinking...");

    try {
      const response = await chatbot.invoke(
        { input: userInput },
        config
      );
      const content = response?.content
        ? messageContentToString(response.content)
        : String(response);
      clearStatus();
      printBot(content.trim());
    } catch (err) {
      clearStatus();
      printError(err.message);
    }
  }
}

main();