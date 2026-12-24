import { DEFAULT_MAX_TOKENS } from "@core/types";
import type {
  GenerateTextResult,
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
  maxTokens?: number;
  verbose?: boolean;
};

// finishReason が "stop" 以外のとき、text は止まるまでの文で、最終の答えではない。
export type AgentResult = {
  text: string;
  finishReason:
    | Exclude<GenerateTextResult["finishReason"], "tool_calls">
    | "max_steps";
  rawFinishReason?: string | undefined;
};

export class Agent {
  private readonly provider: LanguageModel;
  private readonly systemPrompt: string;
  private readonly tools: Tool[];
  private readonly approve: ApproveToolCall | undefined;
  private readonly maxSteps: number;
  private readonly maxTokens: number;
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
    this.maxTokens = config.maxTokens ?? DEFAULT_MAX_TOKENS;
    this.verbose = config.verbose ?? false;
  }

  async run(userInput: string): Promise<AgentResult> {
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
        maxTokens: this.maxTokens,
      });

      if (result.text) {
        lastText = result.text;
      }

      const toolCalls = result.toolCalls ?? [];
      const { finishReason, rawFinishReason } = result;

      // Gemini は道具を呼ぶときも STOP を返すので、stop でも道具を実行して続ける。
      const wantsTools =
        finishReason === "tool_calls" || finishReason === "stop";

      if (!wantsTools || toolCalls.length === 0) {
        return {
          // Anthropic は、拒否の途中までの出力を捨てるよう求めている。
          text: finishReason === "content_filter" ? "" : lastText,
          finishReason:
            finishReason === "tool_calls" ? "unknown" : finishReason,
          rawFinishReason,
        };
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
    }

    if (this.verbose) {
      console.error(`[agent] reached maxSteps (${this.maxSteps})`);
    }

    return { text: lastText, finishReason: "max_steps" };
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
