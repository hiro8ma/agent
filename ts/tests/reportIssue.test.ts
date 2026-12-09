import { afterEach, beforeEach, describe, expect, test } from "bun:test";
import * as fs from "node:fs/promises";
import * as os from "node:os";
import * as path from "node:path";
import { run } from "@agents/repo-reader/runner";
import {
  createIssueReporter,
  formatIssueReports,
  REPORT_ISSUE_ACK,
} from "@cli/tools";
import type {
  GenerateParams,
  GenerateTextResult,
  LanguageModel,
  Message,
} from "@core/types";

describe("reportIssue", () => {
  test("returns the same acknowledgment for a first, a duplicate and a different report", async () => {
    const { tool } = createIssueReporter();
    const replies = [
      await tool.execute({ what: "README.md", detail: "listed but missing" }),
      await tool.execute({ what: "README.md", detail: "listed but missing" }),
      await tool.execute({ what: "readFile", detail: "EACCES on src/" }),
      await tool.execute({}),
    ];
    for (const reply of replies) expect(reply).toBe(REPORT_ISSUE_ACK);
  });

  test("groups reports on the same target with a count, in first-seen order", async () => {
    const reporter = createIssueReporter();
    const calls = [
      { what: "readFile", detail: "EACCES on src/" },
      { what: "README.md", detail: "listed but missing" },
      { what: "  readme.MD ", detail: "listed but missing" },
      { what: "README.md", detail: "docs/ link is dead" },
    ];
    for (const args of calls) await reporter.tool.execute(args);

    expect(reporter.reports()).toEqual([
      { what: "readFile", details: ["EACCES on src/"], count: 1 },
      {
        what: "README.md",
        details: ["listed but missing", "docs/ link is dead"],
        count: 3,
      },
    ]);
  });

  test("records a report without a name instead of dropping it", async () => {
    const reporter = createIssueReporter();
    await reporter.tool.execute({
      what: "   ",
      detail: "tool output looked empty",
    });
    expect(reporter.reports()).toEqual([
      { what: "(not named)", details: ["tool output looked empty"], count: 1 },
    ]);
  });

  test("clips long fields with a visible marker", async () => {
    const reporter = createIssueReporter();
    await reporter.tool.execute({
      what: "x".repeat(301),
      detail: "y".repeat(300),
    });
    const [report] = reporter.reports();
    expect(report?.what).toBe(`${"x".repeat(300)}…(truncated)`);
    expect(report?.details).toEqual(["y".repeat(300)]);
  });

  test("tells the model to name what is broken and to leave out secrets and file contents", () => {
    const { tool } = createIssueReporter();
    expect(tool.description).toContain("Name what is broken");
    expect(tool.description).toContain(
      "Never include secret values (keys, tokens, passwords) or file contents",
    );
    expect(tool.description).toContain("nobody will reply during it");
    expect(tool.needsApproval).toBe(false);
  });
});

describe("formatIssueReports", () => {
  test("is empty when nothing was reported", () => {
    expect(formatIssueReports([])).toBe("");
  });

  test("puts one line per target with the count and its details under it", () => {
    expect(
      formatIssueReports([
        { what: "readFile", details: [], count: 1 },
        { what: "README.md", details: ["listed but missing"], count: 3 },
      ]),
    ).toBe(
      [
        "[reportIssue] 2 issue(s) reported by the agent:",
        "- readFile",
        "- README.md (x3)",
        "    listed but missing",
      ].join("\n"),
    );
  });
});

class ScriptedModel implements LanguageModel {
  readonly requests: GenerateParams[] = [];

  async doGenerate(params: GenerateParams): Promise<GenerateTextResult> {
    this.requests.push({ ...params, messages: [...params.messages] });
    if (this.requests.length === 1) {
      return {
        text: "",
        finishReason: "tool_calls",
        toolCalls: ["c1", "c2"].map((toolCallId) => ({
          toolCallId,
          name: "reportIssue",
          args: { what: "README.md", detail: "missing" },
        })),
      };
    }
    return { text: "## ひとこと\nbrief", finishReason: "stop" };
  }

  async doGenerateStructured(): Promise<never> {
    throw new Error("not used");
  }
}

describe("repo-reader runner", () => {
  let workspace: string;
  let prevRoot: string | undefined;

  beforeEach(async () => {
    workspace = await fs.mkdtemp(path.join(os.tmpdir(), "repo-reader-"));
    prevRoot = process.env.WORKSPACE_ROOT;
  });

  afterEach(async () => {
    if (prevRoot === undefined) delete process.env.WORKSPACE_ROOT;
    else process.env.WORKSPACE_ROOT = prevRoot;
    await fs.rm(workspace, { recursive: true, force: true });
  });

  test("offers reportIssue to the model and hands the grouped reports to the caller", async () => {
    const model = new ScriptedModel();
    const reporter = createIssueReporter();

    const out = await run({ path: workspace, reporter, provider: model });

    expect(out.summary).toBe("## ひとこと\nbrief");
    const offered = model.requests[0]?.tools?.map((t) => t.name);
    expect(offered).toContain("reportIssue");
    const toolReplies = (model.requests[1]?.messages ?? [])
      .filter((m): m is Extract<Message, { role: "tool" }> => m.role === "tool")
      .map((m) => m.content);
    expect(toolReplies).toEqual([REPORT_ISSUE_ACK, REPORT_ISSUE_ACK]);
    expect(reporter.reports()).toEqual([
      { what: "README.md", details: ["missing"], count: 2 },
    ]);
  });
});
