import type { Tool } from "@core/types";

// 中身で応答を変えると、モデルが報告を会話として扱い返事を待つので、毎回同じ文を返す。
export const REPORT_ISSUE_ACK =
  "Report recorded. A person will read it after this run ends; nobody will reply during the run. Continue with the task if you can.";

// 説明で禁じても値やファイルの中身が入りうるので、人に見せる長さを切る。
const MAX_FIELD_CHARS = 300;

export type IssueReport = {
  what: string;
  details: string[];
  count: number;
};

export type IssueReporter = {
  tool: Tool;
  reports(): IssueReport[];
};

function clip(text: string): string {
  const chars = [...text.trim()];
  if (chars.length <= MAX_FIELD_CHARS) return chars.join("");
  return `${chars.slice(0, MAX_FIELD_CHARS).join("")}…(truncated)`;
}

function groupKey(what: string): string {
  return what.replace(/\s+/g, " ").toLowerCase();
}

export function createIssueReporter(): IssueReporter {
  const groups = new Map<string, IssueReport>();

  const tool: Tool = {
    name: "reportIssue",
    description:
      "Report that the task or its environment looks broken: a file or directory the task depends on is missing or unreadable, a tool keeps failing in a way you cannot work around, or the instructions contradict what you find. Name what is broken (a path, a tool name, an error code). Never include secret values (keys, tokens, passwords) or file contents. A person reads the reports after the run; nobody will reply during it.",
    parameters: {
      type: "object",
      properties: {
        what: {
          type: "string",
          description:
            "What is broken, by name: a path, a tool name or an error code. No secret values or file contents.",
        },
        detail: {
          type: "string",
          description:
            "One sentence on what you observed and what you tried. No secret values or file contents.",
        },
      },
      required: ["what"],
    },
    needsApproval: false,
    async execute(args) {
      const what =
        clip(typeof args.what === "string" ? args.what : "") || "(not named)";
      const detail = clip(typeof args.detail === "string" ? args.detail : "");

      const key = groupKey(what);
      const group = groups.get(key);
      if (group) {
        group.count++;
        if (detail && !group.details.includes(detail)) {
          group.details.push(detail);
        }
      } else {
        groups.set(key, { what, details: detail ? [detail] : [], count: 1 });
      }
      return REPORT_ISSUE_ACK;
    },
  };

  return {
    tool,
    reports: () =>
      [...groups.values()].map((g) => ({ ...g, details: [...g.details] })),
  };
}

export function formatIssueReports(reports: IssueReport[]): string {
  if (reports.length === 0) return "";
  const lines = [
    `[reportIssue] ${reports.length} issue(s) reported by the agent:`,
  ];
  for (const r of reports) {
    lines.push(`- ${r.what}${r.count > 1 ? ` (x${r.count})` : ""}`);
    for (const d of r.details) lines.push(`    ${d}`);
  }
  return lines.join("\n");
}
