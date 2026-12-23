import * as path from "node:path";
import { Agent, type AgentResult } from "@cli/agent";
import { readFile, listFiles, type IssueReporter } from "@cli/tools";
import { selectProvider } from "@core/providers/factory";
import type { LanguageModel } from "@core/types";
import { REPO_READER_SYSTEM_PROMPT } from "./prompt";

export type RunInput = {
  path: string;
  // 実行中に返事をする人がいないので、不具合の報告は呼び出し側が受け取り、実行の後に見せる。
  reporter: IssueReporter;
  maxSteps?: number;
  maxTokens?: number;
  verbose?: boolean;
  provider?: LanguageModel;
};

export type RunOutput = Omit<AgentResult, "text"> & {
  summary: string;
};

export async function run(input: RunInput): Promise<RunOutput> {
  const root = path.resolve(input.path);
  process.env.WORKSPACE_ROOT = root;

  const provider = input.provider ?? selectProvider();
  const agent = new Agent({
    provider,
    systemPrompt: REPO_READER_SYSTEM_PROMPT,
    tools: [listFiles, readFile, input.reporter.tool],
    maxSteps: input.maxSteps ?? 20,
    ...(input.maxTokens !== undefined ? { maxTokens: input.maxTokens } : {}),
    verbose: input.verbose ?? false,
  });

  const userPrompt = `Explore the repository rooted at WORKSPACE_ROOT (${root}) and write the architecture brief described in your instructions.`;
  const { text, ...outcome } = await agent.run(userPrompt);
  return { summary: text, ...outcome };
}
