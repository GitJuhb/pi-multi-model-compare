# ADR-0001: Automatic compare behavior observability with gated correction

Date: 2026-06-10
Status: Accepted

## Context

The project requires multi-model compare to reveal recurring agent/model behavior before changing global doctrine such as `AGENTS.md`. The immediate pain is frontend/design compare lanes drifting into failure modes such as backend/API/session scope creep, chat/message/thread terminology creep, and generic visual design.

The compare harness already records compare outcomes and judge analysis. The new requirement is to make compare-lane behavior observable, durable, evidence-backed, and automatic, without requiring manual tags or human scoring.

## Decision

The multi-model compare extension records automatic behavior telemetry for each compare run:

- `agent_behavior_observation_v1` rows are appended to:
  - `~/.local/state/pi-extensions/harness-telemetry/compare-behavior-observations.jsonl`
- `agent_card_v1` rollups are written to:
  - `~/.local/state/pi-extensions/harness-telemetry/compare-agent-cards.json`
- `agent_card_update_event_v1` audit events are appended to:
  - `~/.local/state/pi-extensions/harness-telemetry/compare-agent-card-events.jsonl`

Observations are generated at compare-run completion, before any human winner/action is required. Later compare closeout actions may reference the same observations, but idempotence prevents double-counting the same run observation in cards.

Frontend/design-shaped runs score these automatic dimensions:

- visual distinctiveness
- domain fit
- frontend scope discipline
- backend/API/auth/session creep avoidance
- chat/message/thread/session terminology avoidance
- interaction quality
- accessibility/responsiveness

The behavior cards are routing/correction hints, not permanent labels. Each observation includes context hashes for global agent doctrine, the frontend skill, prompt text, and the compare analysis rubric so stale evidence can be identified after prompt/skill/doctrine/model changes.

## Non-decisions / gates

### Card-informed prompt patches are HITL-gated

Behavior cards may eventually propose per-lane correction patches such as:

> Previous frontend observations for this lane showed backend/API scope creep; keep backend/API/auth/database work out of scope unless explicitly requested.

These patches must not be silently injected into compare prompts by default. Applying behavior-card corrections to future model prompts changes model behavior, so it requires an explicit operator gate such as a command/config toggle and visible trace output.

Allowed without further approval:

- recording observations
- updating cards
- showing card summaries
- proposing candidate prompt patches as text

Not allowed by default:

- silently modifying compare lane prompts from behavior cards
- mutating global `AGENTS.md` or skill files from behavior telemetry
- treating behavior-card rollups as durable doctrine without review

### Probe suites are hypothesis-driven, not background spending

A probe suite means a small, fixed set of synthetic compare prompts used to test known frontend failure modes under controlled conditions. It is not human tagging and not a production user prompt.

Probe runs must be intentional rather than superfluous. A valid probe packet needs:

- a concrete hypothesis, e.g. “Claude CLI Fable is drifting into backend/API scope on frontend-only prompts”
- the decision the evidence will affect, e.g. route choice, prompt patch proposal, skill update proposal, or card invalidation
- the minimum lane set needed to answer it
- a cost/turn cap
- the expected signal and stop condition
- metadata marking the evidence as probe/eval rather than organic compare evidence

Example targeted probes:

1. Frontend-only component: detect backend/API creep when deciding whether a frontend-only guardrail is needed.
2. Domain-specific UI redesign: detect generic SaaS/card/dashboard convergence before promoting a visual-design prompt patch.
3. Non-chat workflow UI: detect chat/message/session terminology creep before changing frontend skill wording.
4. Interaction-state prompt: compare whether candidate routes cover hover/focus/loading/error/empty states enough to route UI critique work.
5. Accessibility/responsive prompt: check a11y and breakpoint awareness only when that dimension is part of the routing or skill decision.

Probe runs should append the same observation/card/event records as ordinary compare runs, with metadata marking them as probe/eval evidence and weighting them separately from organic user-prompt evidence.

Default policy: no scheduled/background probe spending. An on-demand command such as `/compare-probe frontend` is acceptable only if it requires or derives a named probe packet with hypothesis, decision target, lane cap, cost cap, and stop condition.

## Consequences

Positive:

- Compare observability becomes automatic and evidence-backed.
- Frontend/design failure modes can be measured before changing global doctrine.
- Behavior-card evolution is auditable through append-only event logs.
- Future agents can inspect `/compare-cards` and telemetry files instead of relying on chat memory.

Tradeoffs:

- Heuristic observations can produce false positives; cards are advisory, not authority.
- Cards can become stale after prompt/skill/doctrine/model changes; context hashes must be checked before promotion into policy.
- Probe suites and card-informed prompt patches are more powerful than passive observability and therefore need separate gates; probes should be hypothesis-driven and cost-capped, not evergreen background tests.

## Current implementation references

- Extension source:
  - `~/.pi/agent/extensions/multi-model-compare/index.ts`
- User docs:
  - `~/.pi/agent/extensions/multi-model-compare/README.md`
- Handoff that initiated the work:
  - `.pi-extensions/workflow/handoffs/compare-lane-agent-behavior-cards.md`

## Validation

Syntax checks passed after implementation:

```bash
node --experimental-strip-types --check ~/.pi/agent/extensions/multi-model-compare/index.ts
node --experimental-strip-types --check ~/.pi/agent/extensions/multi-model-compare/claude-cli-provider.ts
```
