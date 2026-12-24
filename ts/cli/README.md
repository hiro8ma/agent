# CLI 層

ローカル実行環境。Agent クラス + 思考ループ + Tool 群 + サンドボックス + Context compaction を提供する。

## 責務

- `Agent` クラス（`run` / `streamRun` メソッド）
- 思考ループ（道具の呼び出しがある間は続け、止まった理由を `finishReason` で返す）
- 標準 Tool 群（readFile / writeFile / editFile / listFiles / grep / execCommand / gitClone 等）
- 無人の実行で、課題や環境の不具合を人に残す reportIssue（毎回同じ受け取りの文を返し、同じ対象の報告は回数でまとめる）
- サンドボックス（bwrap / Docker / なし、を選択可能）
- Context compaction（sliding window / summarization）

## 依存

- Core 層（`@core/types`、Provider）

## ファイル構成（予定）

```
cli/
├── agent.ts              Agent クラス + 思考ループ
├── manageContext.ts      compaction（閾値超で要約 → 削除）
├── sandbox.ts            bwrap / Docker / none
├── tools/
│   ├── readFile.ts
│   ├── writeFile.ts
│   ├── editFile.ts       diff-based editing
│   ├── listFiles.ts
│   ├── grep.ts
│   ├── execCommand.ts
│   ├── reportIssue.ts
│   └── gitClone.ts
└── index.ts
```

## 設計方針

- Tool には `needsApproval` フラグを持たせ、破壊的操作は HITL 承認を要求する。ループの関門は実装済み
  - `needsApproval: true` の Tool は、`AgentConfig.approve`（呼び出しの名前と引数を受け取り、許可 / 拒否を返す関数）が `true` を返した呼び出しだけを実行する。許可はその1回にだけ効き、次の呼び出しでもまた聞く
  - approve なしに `needsApproval: true` の Tool を渡すと、Agent の生成で例外を投げる。生成の後に配列へ足された Tool も、呼ばれたときに拒否する
  - 拒否（`true` 以外の返り値と approve の例外を含む）では実行せず、モデルに毎回同じ文 `TOOL_CALL_DENIED` を返す
  - `needsApproval` が `false` か未指定の Tool は、approve に聞かずに実行する
  - 承認の UI（標準入力での確認 / Slack のボタンなど）は phase3 で、まだ無い
- `Agent.run` は `{ text, finishReason, rawFinishReason }` を返す。最終の答えとして使えるのは `finishReason` が `stop` のときだけ

  | `finishReason` | 止まった理由 | `text` |
  |---|---|---|
  | `stop` | モデルが答えを終えた | 最終の答え |
  | `length` | 出力の上限かコンテキストの上限で切れた | 途中までの文 |
  | `max_steps` | 道具の呼び出しが続いたまま `maxSteps` を使い切った | 途中までの文 |
  | `content_filter` | モデルが拒否したか、答えが止められた | 空 |
  | `error` | モデルの応答が壊れている | 途中までの文 |
  | `unknown` | adapter が知らないか、続け方を実装していない理由 | 途中までの文 |

  - `rawFinishReason` は provider が返した値そのもの。今は Anthropic の adapter だけが入れる
  - 道具は `finishReason` が `tool_calls` か `stop` のときだけ実行する。ほかの理由で来た呼び出しは、引数が途中で切れていることがある
- 1回の応答の出力の上限は `AgentConfig.maxTokens` で変える。既定は16,000。Anthropic の SDK は、非 streaming で21,333を超える値を送信の前に例外にする
- diff-based editing は `oldText/newText` 置換、複数マッチ時はエラー返却
- Tool 実行はサンドボックス越しが原則（local 実行は明示的に opt-in）
