#!/usr/bin/env bun
import { run, type RunOutput } from "@agents/repo-reader/runner";
import { createIssueReporter, formatIssueReports } from "@cli/tools";

const STOPPED_EARLY: Record<
  Exclude<RunOutput["finishReason"], "stop">,
  string
> = {
  length: "the output reached a token limit and is cut off",
  max_steps: "the agent used up its steps while still calling tools",
  content_filter: "the model refused, so there is no brief",
  error: "the model returned an invalid response",
  unknown: "the model gave a stop reason this version cannot handle",
};

type Args = {
  path?: string;
  verbose?: boolean;
  help?: boolean;
};

function parseArgs(argv: string[]): Args {
  const args: Args = {};
  for (let i = 0; i < argv.length; i++) {
    const a = argv[i];
    if (a === "--path" || a === "-p") {
      const next = argv[++i];
      if (next !== undefined) args.path = next;
    } else if (a === "--verbose" || a === "-v") {
      args.verbose = true;
    } else if (a === "--help" || a === "-h") {
      args.help = true;
    }
  }
  return args;
}

function printUsage(): void {
  console.log(`repo-reader — explore a repo and emit an architecture brief.

Usage:
  bun run bin/repo-reader.ts --path <dir> [--verbose]

Options:
  --path, -p     Path to the repository to explore (required)
  --verbose, -v  Print step / tool trace to stderr
  --help, -h     Show this message

Issues the agent reports with reportIssue are printed to stderr after the run.

Exit status:
  0  The model finished. The brief is on stdout.
  1  The run failed or stopped before finishing. The reason is on stderr, and
     any text on stdout is partial.

Environment:
  ANTHROPIC_API_KEY  Required.
  LLM_PROVIDER       Default: anthropic
  LLM_MODEL          Default: claude-sonnet-4-5-20250929
`);
}

async function main(): Promise<void> {
  const args = parseArgs(process.argv.slice(2));
  if (args.help) {
    printUsage();
    return;
  }
  if (!args.path) {
    console.error("error: --path is required");
    printUsage();
    process.exit(1);
  }
  if (!process.env.ANTHROPIC_API_KEY) {
    console.error("error: ANTHROPIC_API_KEY is not set");
    process.exit(1);
  }

  const reporter = createIssueReporter();
  try {
    const out = await run({
      path: args.path,
      reporter,
      ...(args.verbose ? { verbose: true } : {}),
    });
    if (out.summary) console.log(out.summary);
    if (out.finishReason !== "stop") {
      const reason = [out.finishReason, out.rawFinishReason]
        .filter(Boolean)
        .join(", ");
      console.error(
        `error: stopped before finishing (${reason}): ${STOPPED_EARLY[out.finishReason]}`,
      );
      process.exitCode = 1;
    }
  } catch (err) {
    const msg = err instanceof Error ? err.message : String(err);
    console.error(`error: ${msg}`);
    process.exitCode = 1;
  } finally {
    const issues = formatIssueReports(reporter.reports());
    if (issues) console.error(issues);
  }
}

await main();
