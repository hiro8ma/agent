import { afterAll, describe, expect, test } from "bun:test";
import * as os from "node:os";
import * as path from "node:path";
import { run } from "@agents/repo-reader/runner";
import { Agent, type AgentConfig } from "@cli/agent";
import { createIssueReporter } from "@cli/tools";
import { generateStructured } from "@core/generate";
import { createAnthropic } from "@core/providers/anthropic";
import type {
  GenerateParams,
  GenerateTextResult,
  LanguageModel,
  Tool,
} from "@core/types";
import { z } from "zod";

class ScriptedModel implements LanguageModel {
  readonly requests: GenerateParams[] = [];

  constructor(private readonly results: GenerateTextResult[]) {}

  async doGenerate(params: GenerateParams): Promise<GenerateTextResult> {
    this.requests.push(params);
    const result = this.results[this.requests.length - 1];
    if (!result) throw new Error("the script has no more results");
    return result;
  }

  async doGenerateStructured(): Promise<never> {
    throw new Error("not used");
  }
}

function writeCall(
  finishReason: GenerateTextResult["finishReason"],
  text = "",
): GenerateTextResult {
  return {
    text,
    finishReason,
    toolCalls: [{ toolCallId: "c1", name: "write", args: { content: "x" } }],
  };
}

async function runAgent(
  results: GenerateTextResult[],
  config: Partial<AgentConfig> = {},
) {
  const model = new ScriptedModel(results);
  const ran: Record<string, unknown>[] = [];
  const write: Tool = {
    name: "write",
    description: "write",
    parameters: { type: "object" },
    async execute(args) {
      ran.push(args);
      return "written";
    },
  };
  const agent = new Agent({
    provider: model,
    systemPrompt: "test",
    tools: [write],
    ...config,
  });
  const result = await agent.run("go");
  return { result, ran, requests: model.requests };
}

describe("Agent.run", () => {
  test("reports a finished answer as stop, also when it lands on the last allowed step", async () => {
    const { result } = await runAgent(
      [writeCall("tool_calls"), { text: "answer", finishReason: "stop" }],
      { maxSteps: 2 },
    );
    expect(result).toMatchObject({ text: "answer", finishReason: "stop" });
  });

  test("reports max_steps when the model still wants a tool on the last allowed step", async () => {
    const { result } = await runAgent(
      [writeCall("tool_calls", "looking"), writeCall("tool_calls")],
      { maxSteps: 2 },
    );
    expect(result).toMatchObject({
      text: "looking",
      finishReason: "max_steps",
    });
  });

  test.each(["length", "error", "unknown"] as const)(
    "keeps the partial text and reports %s",
    async (finishReason) => {
      const { result } = await runAgent([
        { text: "half an ans", finishReason, rawFinishReason: "raw_value" },
      ]);
      expect(result).toEqual({
        text: "half an ans",
        finishReason,
        rawFinishReason: "raw_value",
      });
    },
  );

  test("drops the partial text of a refused answer", async () => {
    const { result } = await runAgent([
      writeCall("tool_calls", "looking"),
      { text: "half an ans", finishReason: "content_filter" },
    ]);
    expect(result).toMatchObject({ text: "", finishReason: "content_filter" });
  });

  test("reports unknown when the model announces tool calls but sends none", async () => {
    const { result } = await runAgent([
      { text: "calling", finishReason: "tool_calls" },
    ]);
    expect(result).toMatchObject({ text: "calling", finishReason: "unknown" });
  });

  test.each(["length", "content_filter", "error", "unknown"] as const)(
    "does not run a tool call that came with %s, because its arguments can be cut off",
    async (finishReason) => {
      const { result, ran, requests } = await runAgent([
        writeCall(finishReason),
        { text: "answer", finishReason: "stop" },
      ]);
      expect(ran).toEqual([]);
      expect(requests).toHaveLength(1);
      expect(result.finishReason).toBe(finishReason);
    },
  );

  test("hands tool results back to the model when the provider reports stop with tool calls", async () => {
    const { result, ran } = await runAgent([
      writeCall("stop"),
      { text: "answer", finishReason: "stop" },
    ]);
    expect(ran).toEqual([{ content: "x" }]);
    expect(result).toMatchObject({ text: "answer", finishReason: "stop" });
  });

  test("sends the configured maxTokens to the model", async () => {
    const { requests } = await runAgent(
      [{ text: "answer", finishReason: "stop" }],
      { maxTokens: 1234 },
    );
    expect(requests.map((r) => r.maxTokens)).toEqual([1234]);
  });
});

test("the repo-reader runner passes maxTokens in and the finish reason out", async () => {
  const provider = new ScriptedModel([
    { text: "half a brief", finishReason: "length", rawFinishReason: "raw" },
  ]);
  const out = await run({
    path: os.tmpdir(),
    reporter: createIssueReporter(),
    provider,
    maxTokens: 1234,
  });
  expect(provider.requests.map((r) => r.maxTokens)).toEqual([1234]);
  expect(out).toEqual({
    summary: "half a brief",
    finishReason: "length",
    rawFinishReason: "raw",
  });
});

const servers: { stop(force?: boolean): unknown }[] = [];
afterAll(() => {
  for (const server of servers) server.stop(true);
});

function serveAnthropic(stopReason: string | null, content: unknown[]) {
  const requests: { max_tokens?: number }[] = [];
  const server = Bun.serve({
    hostname: "127.0.0.1",
    port: 0,
    async fetch(req) {
      requests.push((await req.json()) as { max_tokens?: number });
      return Response.json({
        id: "msg_stub",
        type: "message",
        role: "assistant",
        model: "stub",
        content,
        stop_reason: stopReason,
        stop_sequence: null,
        stop_details: null,
        usage: { input_tokens: 1, output_tokens: 1 },
      });
    },
  });
  servers.push(server);
  return { baseURL: `http://127.0.0.1:${server.port}`, requests };
}

const TEXT = { type: "text", text: "partial" };
const LIST_FILES = {
  type: "tool_use",
  id: "tool_1",
  name: "listFiles",
  input: { path: "." },
};

describe("Anthropic stop_reason", () => {
  test.each([
    ["end_turn", "stop"],
    ["stop_sequence", "stop"],
    ["tool_use", "tool_calls"],
    ["max_tokens", "length"],
    ["model_context_window_exceeded", "length"],
    ["refusal", "content_filter"],
    ["schema_enforcement_failed", "error"],
    ["pause_turn", "unknown"],
    ["server_timeout", "unknown"],
    ["added_after_this_sdk", "unknown"],
    [null, "unknown"],
  ] as const)("maps %p to %p", async (stopReason, finishReason) => {
    const { baseURL } = serveAnthropic(stopReason, [TEXT]);
    const model = createAnthropic({ apiKey: "test", baseURL })("stub");
    const result = await model.doGenerate({
      messages: [{ role: "user", content: "go" }],
    });
    expect(result.finishReason).toBe(finishReason);
    expect(result.rawFinishReason).toBe(stopReason ?? undefined);
  });

  test("a refused structured request fails as a refusal, not as a parse error", async () => {
    const { baseURL } = serveAnthropic("refusal", []);
    const model = createAnthropic({ apiKey: "test", baseURL })("stub");
    const promise = generateStructured({
      model,
      messages: [{ role: "user", content: "go" }],
      schema: z.object({ title: z.string() }),
    });
    await expect(promise).rejects.toMatchObject({ reason: "refusal" });
  });
});

describe("max_tokens sent to Anthropic", () => {
  test("leaves room above 4096 by default and passes the SDK check for non-streaming requests", async () => {
    const { baseURL, requests } = serveAnthropic("end_turn", [TEXT]);
    const provider = createAnthropic({ apiKey: "test", baseURL })("stub");
    await new Agent({ provider, systemPrompt: "test", tools: [] }).run("go");
    await provider.doGenerate({ messages: [{ role: "user", content: "go" }] });
    expect(requests).toHaveLength(2);
    for (const r of requests) expect(r.max_tokens).toBeGreaterThan(4096);
  });

  test("a value that needs streaming fails before anything is sent", async () => {
    const { baseURL, requests } = serveAnthropic("end_turn", [TEXT]);
    const provider = createAnthropic({ apiKey: "test", baseURL })("stub");
    const agent = new Agent({
      provider,
      systemPrompt: "test",
      tools: [],
      maxTokens: 21334,
    });
    await expect(agent.run("go")).rejects.toThrow(/Streaming is required/);
    expect(requests).toEqual([]);
  });
});

describe("repo-reader CLI", () => {
  async function runCli(stopReason: string, content: unknown[]) {
    const { baseURL } = serveAnthropic(stopReason, content);
    const child = Bun.spawn(
      [
        process.execPath,
        path.resolve(import.meta.dir, "../bin/repo-reader.ts"),
        "--path",
        import.meta.dir,
      ],
      {
        // .env のある場所で起動すると、本物の鍵や設定を読み込む。
        cwd: os.tmpdir(),
        env: {
          PATH: process.env.PATH,
          LLM_PROVIDER: "anthropic",
          ANTHROPIC_API_KEY: "test",
          ANTHROPIC_BASE_URL: baseURL,
        },
        stdout: "pipe",
        stderr: "pipe",
      },
    );
    const [stdout, stderr, code] = await Promise.all([
      new Response(child.stdout).text(),
      new Response(child.stderr).text(),
      child.exited,
    ]);
    return { stdout, stderr, code };
  }

  test("exits 0 with nothing on stderr when the brief is complete", async () => {
    expect(await runCli("end_turn", [TEXT])).toEqual({
      stdout: "partial\n",
      stderr: "",
      code: 0,
    });
  });

  test.each([
    ["max_tokens", [TEXT], "partial\n", "length, max_tokens"],
    ["tool_use", [TEXT, LIST_FILES], "partial\n", "max_steps"],
    ["refusal", [TEXT], "", "content_filter, refusal"],
    ["pause_turn", [TEXT], "partial\n", "unknown, pause_turn"],
  ])(
    "exits 1 and names the reason when every response ends with %s",
    async (stopReason, content, stdout, reason) => {
      const result = await runCli(stopReason, content);
      expect(result).toMatchObject({ stdout, code: 1 });
      expect(result.stderr).toContain(`stopped before finishing (${reason})`);
    },
  );
});
