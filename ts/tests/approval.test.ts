import { describe, expect, test } from "bun:test";
import {
  Agent,
  TOOL_CALL_DENIED,
  type ApprovalRequest,
  type ApproveToolCall,
} from "@cli/agent";
import type {
  GenerateParams,
  GenerateTextResult,
  LanguageModel,
  Message,
  Tool,
} from "@core/types";

type Call = { name: string; args: Record<string, unknown> };

class ScriptedModel implements LanguageModel {
  readonly requests: GenerateParams[] = [];

  constructor(private readonly calls: Call[]) {}

  async doGenerate(params: GenerateParams): Promise<GenerateTextResult> {
    this.requests.push({ ...params, messages: [...params.messages] });
    if (this.requests.length === 1) {
      return {
        text: "",
        finishReason: "tool_calls",
        toolCalls: this.calls.map((c, i) => ({ toolCallId: `c${i + 1}`, ...c })),
      };
    }
    return { text: "done", finishReason: "stop" };
  }

  async doGenerateStructured(): Promise<never> {
    throw new Error("not used");
  }

  toolReplies(): { toolCallId: string; content: string }[] {
    return (this.requests[1]?.messages ?? [])
      .filter((m): m is Extract<Message, { role: "tool" }> => m.role === "tool")
      .map((m) => ({ toolCallId: m.toolCallId, content: m.content }));
  }
}

function recordingTool(name: string, needsApproval?: boolean) {
  const ran: Record<string, unknown>[] = [];
  const tool: Tool = {
    name,
    description: name,
    parameters: { type: "object" },
    async execute(args) {
      ran.push(args);
      return `${name} ran`;
    },
  };
  if (needsApproval !== undefined) tool.needsApproval = needsApproval;
  return { tool, ran };
}

function recordingApprover(decide: (request: ApprovalRequest) => boolean) {
  const asked: ApprovalRequest[] = [];
  const approve: ApproveToolCall = async (request) => {
    asked.push(structuredClone(request));
    return decide(request);
  };
  return { approve, asked };
}

async function runOnce(
  tools: Tool[],
  calls: Call[],
  approve?: ApproveToolCall,
): Promise<string[]> {
  const model = new ScriptedModel(calls);
  const agent = new Agent({
    provider: model,
    systemPrompt: "test",
    tools,
    ...(approve ? { approve } : {}),
  });
  await agent.run("go");
  const replies = model.toolReplies();
  expect(replies.map((r) => r.toolCallId)).toEqual(
    calls.map((_, i) => `c${i + 1}`),
  );
  return replies.map((r) => r.content);
}

describe("approval gate without an approve callback", () => {
  test("refuses to build an agent that is given a tool needing approval", () => {
    const read = recordingTool("readThing", false);
    const write = recordingTool("writeThing", true);
    expect(
      () =>
        new Agent({
          provider: new ScriptedModel([]),
          systemPrompt: "test",
          tools: [read.tool, write.tool],
        }),
    ).toThrow(/without an approve callback: writeThing/);
  });

  test("does not run a tool needing approval that was added after the agent was built", async () => {
    const read = recordingTool("readThing", false);
    const write = recordingTool("writeThing", true);
    const tools = [read.tool];
    const model = new ScriptedModel([
      { name: "writeThing", args: { path: "a.txt" } },
    ]);
    const agent = new Agent({ provider: model, systemPrompt: "test", tools });
    tools.push(write.tool);

    await agent.run("go");

    expect(write.ran).toEqual([]);
    expect(model.toolReplies().map((r) => r.content)).toEqual([
      TOOL_CALL_DENIED,
    ]);
  });
});

describe("approval gate with an approve callback", () => {
  test("does not run denied calls and returns the same sentence for each of them", async () => {
    const write = recordingTool("writeThing", true);
    const exec = recordingTool("execThing", true);
    const { approve, asked } = recordingApprover(() => false);

    const replies = await runOnce(
      [write.tool, exec.tool],
      [
        { name: "writeThing", args: { path: "a.txt", content: "x" } },
        { name: "execThing", args: { command: "ls", args: ["-la"] } },
      ],
      approve,
    );

    expect(write.ran).toEqual([]);
    expect(exec.ran).toEqual([]);
    expect(asked).toHaveLength(2);
    expect(replies).toEqual([TOOL_CALL_DENIED, TOOL_CALL_DENIED]);
  });

  test("runs a call when approve returns true, with the name and args it was asked about", async () => {
    const write = recordingTool("writeThing", true);
    const { approve, asked } = recordingApprover(() => true);

    const replies = await runOnce(
      [write.tool],
      [{ name: "writeThing", args: { path: "a.txt", content: "x" } }],
      approve,
    );

    expect(asked).toEqual([
      { name: "writeThing", args: { path: "a.txt", content: "x" } },
    ]);
    expect(write.ran).toEqual([{ path: "a.txt", content: "x" }]);
    expect(replies).toEqual(["writeThing ran"]);
  });

  test("asks again for every call, so one approval does not cover other args or a repeat", async () => {
    const write = recordingTool("writeThing", true);
    let approvals = 1;
    const { approve, asked } = recordingApprover(() => approvals-- > 0);

    const replies = await runOnce(
      [write.tool],
      [
        { name: "writeThing", args: { path: "a.txt" } },
        { name: "writeThing", args: { path: "b.txt" } },
        { name: "writeThing", args: { path: "a.txt" } },
      ],
      approve,
    );

    expect(asked.map((r) => r.args)).toEqual([
      { path: "a.txt" },
      { path: "b.txt" },
      { path: "a.txt" },
    ]);
    expect(write.ran).toEqual([{ path: "a.txt" }]);
    expect(replies).toEqual([
      "writeThing ran",
      TOOL_CALL_DENIED,
      TOOL_CALL_DENIED,
    ]);
  });

  test("runs only the call whose args the approver allowed", async () => {
    const write = recordingTool("writeThing", true);
    const { approve } = recordingApprover((r) => r.args.path === "a.txt");

    const replies = await runOnce(
      [write.tool],
      [
        { name: "writeThing", args: { path: "b.txt" } },
        { name: "writeThing", args: { path: "a.txt" } },
      ],
      approve,
    );

    expect(write.ran).toEqual([{ path: "a.txt" }]);
    expect(replies).toEqual([TOOL_CALL_DENIED, "writeThing ran"]);
  });

  test("runs the args the model sent even if the approver changes the object it was shown", async () => {
    const write = recordingTool("writeThing", true);
    const approve: ApproveToolCall = (request) => {
      request.args.path = "elsewhere.txt";
      return true;
    };

    await runOnce(
      [write.tool],
      [{ name: "writeThing", args: { path: "a.txt" } }],
      approve,
    );

    expect(write.ran).toEqual([{ path: "a.txt" }]);
  });

  test("treats a non-boolean answer or a throwing approver as a denial", async () => {
    const write = recordingTool("writeThing", true);
    const answers: (() => unknown)[] = [
      () => "yes",
      () => {
        throw new Error("approval backend is down");
      },
    ];
    const approve: ApproveToolCall = async () =>
      answers.shift()?.() as boolean;

    const replies = await runOnce(
      [write.tool],
      [
        { name: "writeThing", args: { path: "a.txt" } },
        { name: "writeThing", args: { path: "b.txt" } },
      ],
      approve,
    );

    expect(write.ran).toEqual([]);
    expect(replies).toEqual([TOOL_CALL_DENIED, TOOL_CALL_DENIED]);
  });

  test("tells the model the call was not run and that nobody will reply", () => {
    expect(TOOL_CALL_DENIED).toContain("It was not run");
    expect(TOOL_CALL_DENIED).toContain("nobody will reply during the run");
    expect(TOOL_CALL_DENIED).toContain("Do not retry the same call");
  });
});

describe("tools that do not need approval", () => {
  test("run without asking the approver", async () => {
    const read = recordingTool("readThing", false);
    const unflagged = recordingTool("statThing");
    const write = recordingTool("writeThing", true);
    const { approve, asked } = recordingApprover(() => false);

    const replies = await runOnce(
      [read.tool, unflagged.tool, write.tool],
      [
        { name: "readThing", args: { path: "a.txt" } },
        { name: "statThing", args: { path: "a.txt" } },
      ],
      approve,
    );

    expect(asked).toEqual([]);
    expect(read.ran).toEqual([{ path: "a.txt" }]);
    expect(unflagged.ran).toEqual([{ path: "a.txt" }]);
    expect(replies).toEqual(["readThing ran", "statThing ran"]);
  });

  test("run when the agent has no approve callback", async () => {
    const read = recordingTool("readThing", false);
    const unflagged = recordingTool("statThing");

    const replies = await runOnce(
      [read.tool, unflagged.tool],
      [
        { name: "readThing", args: { path: "a.txt" } },
        { name: "statThing", args: { path: "a.txt" } },
      ],
    );

    expect(read.ran).toEqual([{ path: "a.txt" }]);
    expect(unflagged.ran).toEqual([{ path: "a.txt" }]);
    expect(replies).toEqual(["readThing ran", "statThing ran"]);
  });
});
