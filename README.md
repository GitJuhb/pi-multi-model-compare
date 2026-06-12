# pi-multi-model-compare

ToolBroker-first convex model compare extension for [Pi](https://github.com/mariozechner/pi-coding-agent). The model-facing entrypoint is the `convex_compare` tool; `/cmp` remains a human convenience command.

Run multiple AI models in parallel on the same prompt, judge responses with an automatic rubric, and produce a convex closeout that grafts the best ideas from losing lanes onto the winner.

## Features

- **Parallel multi-model compare** — run up to 9 model lanes concurrently
- **Convex closeout** — automatic pick/prune/graft synthesis that starts from the winner and steals only loser ideas that beat it
- **Rubric-based judging** — derives must/must-not criteria from each prompt, scores candidates 0–10, extracts best unique ideas, flags contradictions
- **Frame variance** — multiply lanes as model × frame (`risk-first`, `contrarian`, `simplest`, etc.) to cover more solution space
- **Model-decided timeouts** — a planner model picks a generous per-run deadline; stuck lanes are pruned automatically
- **Behavior observability** — automatic evidence-backed behavior cards track recurring model strengths/failure modes across runs
- **Claude CLI integration** — optionally route Anthropic models through a local Claude Code subscription for read-only compare with file+web tools
- **Secret scrubbing** — all telemetry/ledger output is automatically scrubbed for API keys, tokens, and credentials
- **Helper lane sessions** — compare lanes can use narrow read-only helper-agent tooling when file evidence improves answers

## Installation

Copy the extension files into your Pi extensions directory:

```bash
mkdir -p ~/.pi/agent/extensions/multi-model-compare
cp index.ts claude-cli-provider.ts helper-lane-session.ts ~/.pi/agent/extensions/multi-model-compare/
```

Restart Pi to load the extension.

## Configuration

Create `~/.pi/agent/compare-models.json` or `.pi/compare-models.json` in your project:

```json
{
  "defaultScope": "recent3",
  "anthropicRoute": "cli",
  "autoCloseout": "convex",
  "autoTimeout": true,
  "supervisedOnly": [
    "provider-name/slow-expensive-model"
  ],
  "defaultSelected": [
    "openai/gpt-5.5",
    "anthropic/fable-5",
    "google/gemini-3.1-pro",
    "zai/glm-5.1",
    "alibaba/qwen3.7-max",
    "deepseek/deepseek-v4-pro",
    "xai/grok-4.3"
  ],
  "presets": {
    "premier": [
      "openai/gpt-5.5",
      "anthropic/fable-5",
      "google/gemini-3.1-pro"
    ],
    "trio": [
      "openai/gpt-5.5",
      "anthropic/fable-5",
      "google/gemini-3.1-pro"
    ]
  },
  "frames": {
    "risk-first": "Attack the prompt as a risk analyst: lead with what fails, the concrete failure modes, the blast radius, and the mitigations that survive contact.",
    "simplest": "Find the simplest thing that could possibly work: minimum moving parts, boring proven tools, smallest diff.",
    "contrarian": "Assume the prompt's premise may be wrong. Steelman the case that the question is mis-framed.",
    "long-horizon": "Answer as the maintainer who owns this in two years: durability, migration paths, observability, operational cost.",
    "user-value": "Anchor on the end user's outcome: what they actually need, the shortest path to visible value."
  },
  "framePresets": {
    "decision": ["risk-first", "contrarian", "simplest"],
    "design": ["simplest", "long-horizon", "user-value"]
  }
}
```

### Config keys

| Key | Default | Description |
|-----|---------|-------------|
| `defaultScope` | `"recent3"` | Default conversation scope for compare prompts |
| `defaultSelected` | (auto) | Model refs to use for `/cmp` and `convex_compare` |
| `presets` | `{}` | Named preset groups of model refs |
| `supervisedOnly` | `[]` | Models only available in interactive picker, never auto-selected |
| `anthropicRoute` | `"cli"` | Route Anthropic models: `"cli"` (Claude Code), `"api"`, or `"extra"` |
| `autoCloseout` | `"convex"` | `"convex"` for automatic closeout, `"off"` for manual result menu |
| `autoTimeout` | `true` | Let planner model decide deadline; `false` for no timeout, or `"8m"` to pin |
| `compareTimeoutMs` | (auto) | Hard timeout override in milliseconds |
| `judgeModel` | (auto) | Pin the judge model; must not be a racing lane |
| `frames` | `{}` | Named frame prompts for variance lanes |
| `framePresets` | `{}` | Named groups of frame ids |

## Model-Facing ToolBroker Tool

The `convex_compare` tool is the primary entrypoint for AI assistants:

```
convex_compare({
  prompt: "Review this architecture for scalability issues",
  preset: "premier",           // optional: named preset
  refs: ["openai/gpt-5.5"],    // optional: explicit model refs
  scope: "recent3",            // optional: full, recent5, recent3, recent1, prompt
  frames: ["risk-first"],      // optional: frame ids from config
  timeout: "auto"              // optional: auto, off, 5m, 90s, etc.
})
```

The tool auto-runs lanes, asks a planner model for the deadline, prunes stuck lanes, and returns the convex closeout as tool output.

## Human Commands

| Command | Description |
|---------|-------------|
| `/cmp [prompt]` | Run convex compare (primary human command) |
| `/compare-models [prompt]` | Alias with picker support |
| `/compare-preset <name>` | Run with a named preset |
| `/compare-scope` | Set default compare scope |
| `/compare-route [api\|cli\|toggle]` | Switch Anthropic routing |
| `/compare-closeout [convex\|manual\|toggle]` | Switch closeout mode |
| `/compare-cards [model]` | Inspect behavior cards |
| `/compare-calibration [on\|off]` | Toggle calibration mode |
| `/compare-history` | Browse past compare prompts |
| `/compare-last-prompt` | Restore last compare prompt |
| `/compare-on` / `/compare-off` | Toggle sticky compare mode |

### Keyboard shortcuts

- `Ctrl+Shift+M` — compare current editor text
- `Alt+M` — fallback shortcut
- `F6` — fallback shortcut

## How It Works

1. The assistant calls `convex_compare` or the user types `/cmp [prompt]`
2. Selected model lanes run in parallel with the configured scope
3. A rubric judge derives must/must-not criteria, scores each candidate, and picks a recommended winner
4. The convex closeout model starts from the winner verbatim and grafts only losing ideas that concretely beat it
5. Contradictions are surfaced, not averaged away
6. The closeout is returned as tool output (or injected as hidden context in manual mode)
7. All actions are recorded in a secret-scrubbed compare ledger for auditing

### Scopes

- `full` — full conversation
- `recent5` — last 5 turns
- `recent3` — last 3 turns (default)
- `recent1` — last 1 turn
- `prompt` — prompt only

### Frame Variance

Frames multiply lanes as model × frame. Three models × two frames covers more solution space than seven models × one frame. Frame ids are defined in config:

```
/cmp frames:risk-first,contrarian "Should we migrate to microservices?"
/cmp frames:decision "Which database should we use?"  (uses framePreset)
/cmp frames:all "Design the auth flow"  (all configured frames)
```

Lanes cap at 9 — use a small preset (e.g. `@trio`) with frames.

### Behavior Observability

Each compare run automatically records evidence-backed behavior observations:

- Frontend/design runs score: visual distinctiveness, domain fit, scope discipline, backend creep avoidance, interaction quality, accessibility
- Observations roll up into model behavior cards with recurring strengths and failure modes
- Cards are routing hints, not permanent labels — they include context hashes for invalidation

Inspect cards with `/compare-cards` or `/compare-cards model-name`.

### Telemetry Files

All telemetry is secret-scrubbed and written to `~/.local/state/pi-extensions/harness-telemetry/`:

- `compare-ledger.jsonl` — every compare action with judge verdicts and lane costs
- `compare-behavior-observations.jsonl` — per-lane behavior observations
- `compare-agent-cards.json` — rolled-up model behavior cards
- `compare-agent-card-events.jsonl` — card change audit trail

## Claude CLI Integration

When `anthropicRoute` is `"cli"`, Anthropic/Fable models are routed through the local Claude Code subscription:

- Uses `claude -p --model fable --effort xhigh`
- Read-only: file and web tools only, no writes or shell commands
- Startup flag `--compare-claude-cli` forces CLI routing for the session

## Architecture Decision Records

- [`docs/adr/0001-automatic-compare-behavior-observability.md`](docs/adr/0001-automatic-compare-behavior-observability.md) — Automatic behavior observability with gated correction

## Requirements

- [Pi coding agent](https://github.com/mariozechner/pi-coding-agent) v0.73+
- Node.js with TypeScript support (`--experimental-strip-types`)
- At least one configured AI model provider
- (Optional) Claude Code CLI for subscription-based Anthropic routing

## License

MIT
