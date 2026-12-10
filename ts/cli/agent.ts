import type {
  LanguageModel,
  Message,
  Tool,
  ToolCall,
} from "@core/types";

// 理由や道具の名前で文を変えると、モデルが拒否を会話として扱い返事を待つので、毎回同じ文を返す。
export const TOOL_CALL_DENIED =
  "Tool call denied. It was not run, and nobody will reply during the run. Do not retry the same call; continue without it or finish with what you have.";

export type ApprovalRequest = {
  name: string;
  args: Record<string, unknown>;
};

export type ApproveToolCall = (
  request: ApprovalRequest,
) => boolean | Promise<boolean>;

export type AgentConfig = {
  provider: LanguageModel;
  systemPrompt: string;
  tools: Tool[];
  approve?: ApproveToolCall;
  maxSteps?: number;
  verbose?: boolean;
};

export class Agent {
  private readonly provider: LanguageModel;
  private readonly systemPrompt: string;
  private readonly tools: Tool[];
  private readonly approve: ApproveToolCall | undefined;
  private readonly maxSteps: number;
  private readonly verbose: boolean;

  constructor(config: AgentConfig) {
    const gated = config.tools.filter((t) => t.needsApproval === true);
    if (gated.length > 0 && !config.approve) {
      throw new Error(
        `tools that need approval were given without an approve callback: ${gated.map((t) => t.name).join(", ")}`,
      );
    }
    this.provider = config.provider;
    this.systemPrompt = config.systemPrompt;
    this.tools = config.tools;
    this.approve = config.approve;
    this.maxSteps = config.maxSteps ?? 10;
    this.verbose = config.verbose ?? false;
  }

  async run(userInput: string): Promise<string> {
    const messages: Message[] = [
      { role: "system", content: this.systemPrompt },
      { role: "user", content: userInput },
    ];

    let lastText = "";
    let step = 0;

    while (step < this.maxSteps) {
      step++;
      if (this.verbose) {
        console.error(`[agent] step ${step}/${this.maxSteps}`);
      }

      const result = await this.provider.doGenerate({
        messages,
        tools: this.tools,
        maxTokens: 4096,
      });

      if (result.text) {
        lastText = result.text;
      }

      const toolCalls = result.toolCalls ?? [];

      if (toolCalls.length === 0) {
        if (result.text) {
          messages.push({ role: "assistant", content: result.text });
        }
        break;
      }

      messages.push({
        role: "assistant",
        content: result.text,
        toolCalls,
      });

      for (const call of toolCalls) {
        const toolResult = await this.executeTool(call);
        messages.push({
          role: "tool",
          toolCallId: call.toolCallId,
          name: call.name,
          content: toolResult,
        });
      }

      if (result.finishReason === "stop") {
        break;
      }
    }

    if (step >= this.maxSteps && this.verbose) {
      console.error(`[agent] reached maxSteps (${this.maxSteps})`);
    }

    return lastText;
  }

  private async executeTool(call: ToolCall): Promise<string> {
    const tool = this.tools.find((t) => t.name === call.name);
    if (!tool) {
      return `error: unknown tool ${call.name}`;
    }
    if (this.verbose) {
      console.error(`[tool] ${call.name}(${JSON.stringify(call.args)})`);
    }
    if (tool.needsApproval === true && !(await this.isApproved(call))) {
      if (this.verbose) {
        console.error(`[tool] ${call.name} denied`);
      }
      return TOOL_CALL_DENIED;
    }
    try {
      const out = await tool.execute(call.args);
      return out;
    } catch (err) {
      const msg = err instanceof Error ? err.message : String(err);
      return `error: ${msg}`;
    }
  }

  // tools は呼び出し側の配列を参照で持つので、生成の後に足された道具もここで止める。
  private async isApproved(call: ToolCall): Promise<boolean> {
    if (!this.approve) return false;
    try {
      // 承認する側が引数を書き換えても、実行するのは見せた時点の引数にする。
      const decision = await this.approve({
        name: call.name,
        args: structuredClone(call.args),
      });
      return decision === true;
    } catch (err) {
      if (this.verbose) {
        const msg = err instanceof Error ? err.message : String(err);
        console.error(`[tool] approve failed for ${call.name}: ${msg}`);
      }
      return false;
    }
  }
}
