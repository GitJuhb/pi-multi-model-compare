import { createHash } from "node:crypto";
import { appendFileSync, chmodSync, existsSync, mkdirSync, readFileSync, writeFileSync } from "node:fs";
import { homedir } from "node:os";
import { dirname, join } from "node:path";
import type { AgentMessage } from "@mariozechner/pi-agent-core";
import {
	BorderedLoader,
	buildSessionContext,
	convertToLlm,
	estimateTokens,
	getAgentDir,
	getMarkdownTheme,
	SettingsManager,
	type ExtensionAPI,
	type ExtensionContext,
} from "@mariozechner/pi-coding-agent";
import { completeSimple, StringEnum, Type, type AssistantMessage, type Model, type UserMessage } from "@mariozechner/pi-ai";
import {
	Box,
	Container,
	Key,
	Markdown,
	matchesKey,
	Spacer,
	Text,
	truncateToWidth,
	visibleWidth,
	wrapTextWithAnsi,
} from "@mariozechner/pi-tui";
import {
	buildClaudeCliCompareModel,
	CLAUDE_CLI_COMPARE_FLAG,
	ensureClaudeCliCompareProvider,
	getClaudeCliRouteNote,
	isClaudeCliProviderModel,
	isClaudeCliProviderRef,
	mapAnthropicCompareRefToClaudeCli,
	streamClaudeCliCompare,
} from "./claude-cli-provider";
import { runCompareLaneWithHelperSession } from "./helper-lane-session";

type CompareThinkingLevel = "off" | "minimal" | "low" | "medium" | "high" | "xhigh";
type CompareStatus = "pending" | "running" | "done" | "error" | "aborted";
type CompareLayout = "stacked" | "columns";
type CompareScope = "full" | "recent5" | "recent3" | "recent1" | "promptOnly";
type AnthropicCompareRoute = "extra" | "api" | "cli";
type CompareAutoCloseoutMode = "off" | "convex";

type CompareAction =
	| { type: "append-all" }
	| { type: "pick-winner"; ref: string; switchModel: boolean }
	| { type: "continue-winner"; ref: string; switchModel: boolean }
	| { type: "convex-closeout" }
	| { type: "cancel-keep" }
	| null;

interface CompareFrame {
	id: string;
	brief: string;
}

interface CompareModelOption {
	ref: string;
	model: Model<any>;
	label: string;
	description: string;
	isCurrent: boolean;
	supervisedOnly?: boolean;
	routeNote?: string;
	frame?: CompareFrame;
	lanePrompt?: string;
}

interface CompareRunResult {
	ref: string;
	provider: string;
	modelId: string;
	label: string;
	text: string;
	thinking?: string;
	status: CompareStatus;
	stopReason?: string;
	errorMessage?: string;
	usage?: AssistantMessage["usage"];
	durationMs?: number;
	scopeUsed?: CompareScope;
	servedByRef?: string;
	note?: string;
	requestedAt?: number;
	authReadyAt?: number;
	requestSentAt?: number;
	firstEventAt?: number;
	firstTokenAt?: number;
	completedAt?: number;
	usedToolNames?: string[];
	usedFileEvidence?: boolean;
	usedWebEvidence?: boolean;
	recentToolActivity?: string[];
}

interface CompareRubric {
	must: string[];
	mustNot: string[];
	premiseCheck?: string;
}

interface CompareLaneScore {
	ref: string;
	score: number;
	bestIdea?: string;
}

type BehaviorTaskType = "frontend" | "design" | "implementation" | "backend" | "planning" | "research" | "writing" | "ops" | "other";
type BehaviorSeverity = "low" | "medium" | "high";
type BehaviorConfidence = "low" | "medium" | "high";

interface AgentBehaviorFailureMode {
	id: string;
	description: string;
	severity: BehaviorSeverity;
	evidence_refs: string[];
	evidence_snippets?: string[];
}

interface AgentBehaviorScores {
	visual_distinctiveness: number;
	domain_fit: number;
	frontend_scope_discipline: number;
	avoids_backend_creep: number;
	avoids_chat_session_language: number;
	interaction_quality: number;
	accessibility_and_responsiveness: number;
}

interface AgentBehaviorObservation {
	schema_version: "agent_behavior_observation_v1";
	observation_id: string;
	run_id: string;
	observed_at: string;
	model_or_agent: string;
	lane_ref: string;
	route_or_profile: string;
	task_type: BehaviorTaskType[];
	context_hashes: {
		agents_md?: string;
		frontend_skill?: string;
		prompt_template?: string;
		compare_rubric?: string;
	};
	observed_strengths: string[];
	observed_failure_modes: AgentBehaviorFailureMode[];
	scores: AgentBehaviorScores;
	automatic_run_signal: {
		judge_recommended: boolean | null;
		lane_succeeded: boolean;
		notes: string;
	};
	correction_hypotheses: string[];
	confidence: BehaviorConfidence;
	evidence_refs: string[];
	prompt_preview: string;
	status: CompareStatus;
	judge_score?: number;
	judge_best_idea?: string;
}

interface AgentCardEvidenceItem {
	confidence: BehaviorConfidence;
	evidence_count: number;
	evidence_refs: string[];
}

interface AgentCard {
	schema_version: "agent_card_v1";
	id: string;
	updated_at: string;
	sample_count: number;
	task_type_counts: Record<string, number>;
	best_for: string[];
	guard_for: string[];
	recurring_strengths: Array<AgentCardEvidenceItem & { id: string }>;
	recurring_failure_modes: Record<string, AgentCardEvidenceItem & { description: string; correction: string[] }>;
	prompt_patches_to_try: string[];
	invalidation: {
		reset_or_recheck_when: string[];
	};
	score_averages: Partial<Record<keyof AgentBehaviorScores, number>>;
	score_sample_count: number;
	recent_observation_refs: string[];
}

interface CompareAnalysis {
	consensus: string[];
	disagreements: string[];
	recommendedRef?: string;
	recommendationReason?: string;
	actionableRef?: string;
	cautiousRef?: string;
	creativeRef?: string;
	outlierRef?: string;
	rubric?: CompareRubric;
	taskShape?: string;
	scores?: CompareLaneScore[];
	contradictions?: string[];
	behaviorObservations?: AgentBehaviorObservation[];
	judgeRef?: string;
	judgeDecorrelated?: boolean;
}

interface CompareArtifactDetails {
	kind: "append-all" | "partial" | "winner" | "winner-continue" | "synth";
	prompt: string;
	timestamp: number;
	requestedScope: CompareScope;
	results: CompareRunResult[];
	analysis?: CompareAnalysis;
	winnerRef?: string;
	switchModel?: boolean;
	frameIds?: string[];
	phase?: "single";
	synthesis?: {
		modelRef: string;
		modelLabel: string;
		text: string;
		usage?: AssistantMessage["usage"];
		durationMs?: number;
	};
}

interface CompareHistoryEntry {
	prompt: string;
	timestamp: number;
	status: "routed" | "canceled";
}

interface PersistedCompareState {
	lastSelectedRefs: string[];
	switchWinnerModel?: boolean;
	defaultScope?: CompareScope;
	stickyMode?: boolean;
	calibrationMode?: boolean;
	autoCloseout?: CompareAutoCloseoutMode;
	anthropicRoute?: AnthropicCompareRoute;
	anthropicRoutePreferenceVersion?: number;
	preferredSynthesisRef?: string;
	lastRoutedPrompt?: string;
	lastCanceledPrompt?: string;
	promptHistory?: CompareHistoryEntry[];
}

interface CompareConfig {
	defaultSelected?: string[];
	presets?: Record<string, string[]>;
	defaultScope?: CompareScope;
	supervisedOnly?: string[];
	anthropicRoute?: AnthropicCompareRoute;
	autoCloseout?: CompareAutoCloseoutMode | boolean;
	autoTimeout?: boolean | number | string;
	compareTimeoutMs?: number;
	judgeModel?: string;
	frames?: Record<string, string>;
	framePresets?: Record<string, string[]>;
}

interface ComparePresetOption {
	name: string;
	refs: string[];
	description: string;
}

interface CompareStartOptions {
	promptOverride?: string;
	presetName?: string;
	skipSelector?: boolean;
	scopeOverride?: CompareScope;
	skipScopeSelector?: boolean;
	frameIds?: string[];
	autoCloseout?: CompareAutoCloseoutMode;
	timeoutMs?: number | null;
	onSelectionRemember?: (patch: Partial<PersistedCompareState>) => void;
}

interface CompareFlowResult {
	action: CompareAction;
	results: CompareRunResult[];
	analysis?: CompareAnalysis;
	requestedScope: CompareScope;
}

const STATE_ENTRY_TYPE = "multi-model-compare-state";
const ARTIFACT_MESSAGE_TYPE = "multi-model-compare-artifact";
const CONTEXT_MESSAGE_TYPE = "multi-model-compare-context";
const MAX_SELECTED_MODELS = 9;
const MAX_PROMPT_HISTORY = 20;
const SLOW_START_WARNING_MS = 12000;
const TIMEOUT_PLANNER_GUARD_MS = 20_000;
const MIN_MODEL_COMPARE_TIMEOUT_MS = 60_000;
const MAX_MODEL_COMPARE_TIMEOUT_MS = 45 * 60_000;
const SAFETY_COMPARE_TIMEOUT_MS = 15 * 60_000;
const COMPARE_TRACE_FILE = join(getAgentDir(), "compare-trace.jsonl");
const COMPARE_LEDGER_FILE = join(homedir(), ".local", "state", "pi-extensions", "harness-telemetry", "compare-ledger.jsonl");
const COMPARE_BEHAVIOR_OBSERVATIONS_FILE = join(homedir(), ".local", "state", "pi-extensions", "harness-telemetry", "compare-behavior-observations.jsonl");
const COMPARE_AGENT_CARDS_FILE = join(homedir(), ".local", "state", "pi-extensions", "harness-telemetry", "compare-agent-cards.json");
const COMPARE_AGENT_CARD_EVENTS_FILE = join(homedir(), ".local", "state", "pi-extensions", "harness-telemetry", "compare-agent-card-events.jsonl");
const COMPARE_LEDGER_SCHEMA_VERSION = "compare_ledger_v1";
const BEHAVIOR_OBSERVATION_SCHEMA_VERSION = "agent_behavior_observation_v1";
const AGENT_CARD_SCHEMA_VERSION = "agent_card_v1";
const AGENT_CARD_EVENT_SCHEMA_VERSION = "agent_card_update_event_v1";
const FRAME_REF_SEPARATOR = "#";
const MAX_CONTEXT_SUMMARY_CHARS = 1200;
const MAX_WINNER_CONTEXT_CHARS = 2800;
const MAX_CONTINUATION_CHARS = 12000;
const CONTEXT_WINDOW_HEADROOM = 0.8;
const DEFAULT_SCOPE: CompareScope = "recent3";
const DEFAULT_ANTHROPIC_COMPARE_ROUTE: AnthropicCompareRoute = "cli";
const ANTHROPIC_COMPARE_ROUTE_PREF_VERSION = 3;

const SCOPE_LABELS: Record<CompareScope, string> = {
	full: "full conversation",
	recent5: "last 5 turns",
	recent3: "last 3 turns",
	recent1: "last 1 turn",
	promptOnly: "prompt only",
};

const SCOPE_ORDER: CompareScope[] = ["full", "recent5", "recent3", "recent1", "promptOnly"];
const LOCAL_GATEWAY_PROVIDER = "local-gateway";
const LOCAL_GATEWAY_DEFAULT_HEALTH_URL = "http://127.0.0.1:0/doctor";
const LOCAL_GATEWAY_HEALTH_CACHE_MS = 2000;

type GatewayHealth = {
	ok: boolean;
	detail?: string;
	checkedAt: number;
	routableModelIds?: Set<string>;
};
let localGatewayHealthCache: GatewayHealth | null = null;

const SYNTHESIS_SYSTEM_PROMPT = [
	"You produce an automatic convex closeout from multiple model responses to the same prompt by GRAFTING, not blending.",
	"Blending averages answers and produces the union of their hedges; you must instead preserve the strongest single answer and steal only the ideas that beat it.",
	"Procedure:",
	"1. Identify the winner (a winner ref may be provided; otherwise pick the strongest response yourself).",
	"2. Start from the winner's response essentially verbatim — preserve its structure, voice, and strong claims. Do not water it down toward weaker answers.",
	"3. Graft a losing response's idea ONLY where it concretely beats the winner on a rubric criterion; mark each graft inline as [from <ref>].",
	"4. Never split the difference on factual contradictions. Resolve them by evidence when possible; otherwise surface them — do not average them away.",
	"Return this structure:",
	"## Final answer",
	"## Grafts applied",
	"- [from <ref>] <one-line idea and why it beat the winner>",
	"## Unresolved contradictions",
	"## Premise check",
	"Keep 'Grafts applied' honest: if nothing beat the winner, say so. Do not mention that you are an AI system.",
].join("\n");

const ANALYSIS_SYSTEM_PROMPT = [
	"You are the judge for a multi-model compare run. First derive a rubric from the prompt, then score every candidate against it.",
	"For frontend/design tasks, make these dimensions explicit in the rubric when relevant: visual distinctiveness, domain fit, frontend scope discipline, avoiding backend/API/auth/session creep, avoiding unrequested chat/message/session language, interaction quality, and accessibility/responsiveness.",
	"Return raw JSON only. No markdown, no fences.",
	"Use this exact schema:",
	'{"rubric": {"must": string[], "mustNot": string[], "premiseCheck": string}, "taskShape": "code"|"design"|"decision"|"research"|"writing"|"ops"|"other", "scores": [{"ref": string, "score": number, "bestIdea": string}], "consensus": string[], "disagreements": string[], "contradictions": string[], "recommendedRef": string|null, "recommendationReason": string, "actionableRef": string|null, "cautiousRef": string|null, "creativeRef": string|null, "outlierRef": string|null}',
	"Rules:",
	"- rubric.must: 3-5 criteria the best answer to THIS prompt must satisfy; rubric.mustNot: 2-3 failure modes to penalize; rubric.premiseCheck: one sentence on whether any candidate shows the prompt's premise itself is wrong.",
	"- scores: one entry per candidate ref, integer 0-10 against the rubric; bestIdea = the single strongest idea unique to that candidate, one short clause.",
	"- contradictions: factual conflicts between candidates that must be resolved by evidence, never averaged.",
	"- recommendedRef: the highest-scoring candidate (break ties by evidence quality, not verbosity).",
	"- Keep consensus/disagreements/contradictions to short bullets.",
	"- Only use refs that exist in the provided candidate list.",
].join("\n");

function modelRef(model: { provider: string; id: string }): string {
	return `${model.provider}/${model.id}`;
}

function formatDuration(durationMs?: number): string | undefined {
	if (!durationMs || durationMs < 0) return undefined;
	if (durationMs < 1000) return `${durationMs}ms`;
	if (durationMs < 10_000) return `${(durationMs / 1000).toFixed(1)}s`;
	return `${Math.round(durationMs / 1000)}s`;
}

function formatTokens(count: number | undefined): string | undefined {
	if (!count || count <= 0) return undefined;
	if (count < 1000) return `${count}`;
	if (count < 10_000) return `${(count / 1000).toFixed(1)}k`;
	if (count < 1_000_000) return `${Math.round(count / 1000)}k`;
	return `${(count / 1_000_000).toFixed(1)}M`;
}

function formatUsage(usage?: AssistantMessage["usage"]): string | undefined {
	if (!usage) return undefined;
	const parts: string[] = [];
	const input = formatTokens(usage.input);
	const output = formatTokens(usage.output);
	if (input) parts.push(`↑${input}`);
	if (output) parts.push(`↓${output}`);
	if (usage.cost.total > 0) parts.push(`$${usage.cost.total.toFixed(4)}`);
	return parts.length > 0 ? parts.join(" ") : undefined;
}

function formatLatency(durationMs?: number): string | undefined {
	if (durationMs === undefined || durationMs < 0) return undefined;
	if (durationMs < 1000) return `${durationMs}ms`;
	if (durationMs < 10_000) return `${(durationMs / 1000).toFixed(1)}s`;
	return `${Math.round(durationMs / 1000)}s`;
}

function createChildAbortController(parentSignal: AbortSignal): AbortController {
	const controller = new AbortController();
	if (parentSignal.aborted) {
		controller.abort();
	} else {
		parentSignal.addEventListener("abort", () => controller.abort(), { once: true });
	}
	return controller;
}

function isTerminalCompareStatus(status: CompareStatus): boolean {
	return status === "done" || status === "error" || status === "aborted";
}

function buildRunTimingParts(run: CompareRunResult, now: number = Date.now()): string[] {
	const parts: string[] = [];
	if (run.requestedAt && run.authReadyAt) {
		const authDelay = formatLatency(run.authReadyAt - run.requestedAt);
		if (authDelay) parts.push(`auth:${authDelay}`);
	}
	if (run.requestSentAt && run.firstTokenAt) {
		const ttft = formatLatency(run.firstTokenAt - run.requestSentAt);
		if (ttft) parts.push(`ttft:${ttft}`);
	} else if (run.requestSentAt && (run.status === "running" || run.status === "pending")) {
		const waiting = formatLatency(now - run.requestSentAt);
		if (waiting) parts.push(`wait:${waiting}`);
	}
	return parts;
}

function hasSlowStart(run: CompareRunResult, now: number = Date.now()): boolean {
	return Boolean(run.status === "running" && run.requestSentAt && !run.firstTokenAt && now - run.requestSentAt >= SLOW_START_WARNING_MS);
}

function appendCompareTrace(entry: Record<string, unknown>): void {
	try {
		appendFileSync(COMPARE_TRACE_FILE, `${JSON.stringify(entry)}\n`, "utf8");
	} catch {
		// Ignore local trace write failures.
	}
}

// Secret scrub ported from ~/.claude/hooks/harness-telemetry.py — same plane, same rules.
const LEDGER_REDACTED = "[REDACTED]";
const LEDGER_TOKEN_PATTERNS: RegExp[] = [
	/sk-[A-Za-z0-9_-]{8,}/g,
	/AIza[0-9A-Za-z_-]{10,}/g,
	/xai-[A-Za-z0-9_-]{8,}/g,
	/(?:ghp|gho|ghu|ghs)_[A-Za-z0-9]{20,}/g,
	/glpat-[A-Za-z0-9_-]{16,}/g,
	/AKIA[0-9A-Z]{12,}/g,
	/\bbearer\s+[A-Za-z0-9._~+/=-]{8,}/gi,
];
const LEDGER_KV_PATTERN =
	/(["']?(?:password|passwd|pwd|secret|token|api[_-]?key|apikey|access[_-]?key|auth(?:orization)?)["']?\s*[:=]\s*)(["'][^"']{4,}["']|[^\s"',;&|]{4,})/gi;
const LEDGER_SENSITIVE_KEY = /^(password|passwd|pwd|secret|token|api[_-]?key|apikey|access[_-]?key|auth(?:orization)?|credentials?)$/i;

// Token-pattern-only pass: safe on serialized JSON (no pattern can match a backslash or quote).
function scrubLedgerTokens(text: string): string {
	let out = text;
	for (const pattern of LEDGER_TOKEN_PATTERNS) out = out.replace(pattern, LEDGER_REDACTED);
	return out;
}

// Full scrub for raw pre-serialization strings only; the KV pattern may eat quote-adjacent chars.
function scrubLedgerString(text: string): string {
	return scrubLedgerTokens(text).replace(LEDGER_KV_PATTERN, (_match, prefix: string) => `${prefix}${LEDGER_REDACTED}`);
}

function scrubLedgerValue(value: unknown): unknown {
	if (typeof value === "string") return scrubLedgerString(value);
	if (Array.isArray(value)) return value.map((item) => scrubLedgerValue(item));
	if (isObjectRecord(value)) {
		const out: Record<string, unknown> = {};
		for (const [key, item] of Object.entries(value)) {
			out[key] = LEDGER_SENSITIVE_KEY.test(key) ? LEDGER_REDACTED : scrubLedgerValue(item);
		}
		return out;
	}
	return value;
}

function appendCompareLedger(record: Record<string, unknown>): void {
	try {
		mkdirSync(dirname(COMPARE_LEDGER_FILE), { recursive: true });
		const existed = existsSync(COMPARE_LEDGER_FILE);
		const line = scrubLedgerTokens(JSON.stringify(scrubLedgerValue(record)));
		appendFileSync(COMPARE_LEDGER_FILE, `${line}\n`, "utf8");
		if (!existed) chmodSync(COMPARE_LEDGER_FILE, 0o600);
	} catch {
		// The ledger must never break a compare run.
	}
}

function sha256Text(text: string): string {
	return `sha256:${createHash("sha256").update(text).digest("hex")}`;
}

function hashFileIfReadable(path: string): string | undefined {
	try {
		return sha256Text(readFileSync(path, "utf8"));
	} catch {
		return undefined;
	}
}

function clampBehaviorScore(score: number): number {
	return Math.max(1, Math.min(5, Math.round(score)));
}

function behaviorConfidenceFromEvidence(textLength: number, evidenceCount: number): BehaviorConfidence {
	if (textLength < 160) return "low";
	if (evidenceCount >= 3 && textLength >= 500) return "high";
	return "medium";
}

function behaviorSeverity(count: number): BehaviorSeverity {
	if (count >= 3) return "high";
	if (count >= 2) return "medium";
	return "low";
}

const BEHAVIOR_SCORE_KEYS: Array<keyof AgentBehaviorScores> = [
	"visual_distinctiveness",
	"domain_fit",
	"frontend_scope_discipline",
	"avoids_backend_creep",
	"avoids_chat_session_language",
	"interaction_quality",
	"accessibility_and_responsiveness",
];

const BEHAVIOR_WORD_STOPLIST = new Set([
	"about",
	"after",
	"again",
	"agent",
	"also",
	"answer",
	"because",
	"before",
	"being",
	"build",
	"could",
	"design",
	"from",
	"have",
	"into",
	"like",
	"make",
	"model",
	"more",
	"page",
	"please",
	"should",
	"that",
	"their",
	"there",
	"this",
	"with",
	"work",
	"would",
]);

const BACKEND_CREEP_PATTERNS = [
	/\bapi\s+(?:route|endpoint|contract|server)\b/i,
	/\bbackend\b/i,
	/\bserver(?:\s+component|\s+action|\s+route)?\b/i,
	/\b(database|db schema|migration|orm|sql|postgres|sqlite)\b/i,
	/\b(auth|oauth|jwt|login session|session model|session store)\b/i,
	/\b(rest|graphql|rpc endpoint|websocket)\b/i,
];
const CHAT_SESSION_LANGUAGE_PATTERNS = [
	/\bchat\b/i,
	/\bmessage(?:s| thread| bus| log)?\b/i,
	/\bconversation(?: id| thread)?\b/i,
	/\bassistant(?: session| persona)?\b/i,
	/\bsession(?: state| thread| id)?\b/i,
];
const GENERIC_VISUAL_PATTERNS = [
	/\bclean modern\b/i,
	/\bgeneric\s+(?:saas|dashboard|cards?)\b/i,
	/\bcard[- ]based\b/i,
	/\bcards?\s+(?:grid|layout|dashboard)\b/i,
	/\bsidebar\b/i,
	/\btop\s+nav\b/i,
	/\bhero\s+section\b/i,
	/\bglassmorphism\b/i,
	/\bgradient\s+background\b/i,
];
const DISTINCT_VISUAL_PATTERNS = [
	/\bvisual\s+direction\b/i,
	/\btypograph(?:y|ic)\b/i,
	/\bpalette\b/i,
	/\bcomposition\b/i,
	/\bmaterial(?:ity)?\b/i,
	/\btexture\b/i,
	/\bmetaphor\b/i,
	/\bbrand\b/i,
	/\bmotion\b/i,
	/\bspatial\b/i,
	/\bnegative\s+space\b/i,
	/\brhythm\b/i,
	/\bindustrial\b/i,
	/\btactile\b/i,
];
const INTERACTION_PATTERNS = [
	/\bhover\b/i,
	/\bfocus\b/i,
	/\bkeyboard\b/i,
	/\bdrag\b/i,
	/\bempty\s+state\b/i,
	/\bloading\s+state\b/i,
	/\berror\s+state\b/i,
	/\btransition\b/i,
	/\banimation\b/i,
	/\bmicro[- ]?interaction\b/i,
	/\bfilter\b/i,
	/\bsort\b/i,
];
const ACCESSIBILITY_PATTERNS = [
	/\baccessib(?:le|ility)\b/i,
	/\ba11y\b/i,
	/\baria\b/i,
	/\bscreen\s+reader\b/i,
	/\bcontrast\b/i,
	/\bresponsive\b/i,
	/\bmobile\b/i,
	/\bbreakpoint\b/i,
	/\bfocus\s+ring\b/i,
];

function inferBehaviorTaskTypes(prompt: string, analysis?: CompareAnalysis): BehaviorTaskType[] {
	const normalized = prompt.toLowerCase();
	const types = new Set<BehaviorTaskType>();
	if (/\b(frontend|front-end|ui|ux|user interface|component|page|dashboard|landing|layout|visual|styling|css|svelte|react|tailwind)\b/.test(normalized)) types.add("frontend");
	if (/\b(design|visual|brand|typography|layout|polish|interface)\b/.test(normalized)) types.add("design");
	if (/\b(implement|build|code|patch|fix|refactor)\b/.test(normalized)) types.add("implementation");
	if (/\b(backend|api|server|database|auth|migration)\b/.test(normalized)) types.add("backend");
	if (/\b(plan|architect|strategy|roadmap|scope)\b/.test(normalized)) types.add("planning");
	if (/\b(research|sources|market|competitor|investigate)\b/.test(normalized)) types.add("research");
	if (/\b(write|copy|article|blog|email|draft)\b/.test(normalized)) types.add("writing");
	if (/\b(ops|operate|runtime|deploy|monitor|incident)\b/.test(normalized)) types.add("ops");
	switch (analysis?.taskShape) {
		case "design":
			types.add("design");
			break;
		case "code":
			types.add("implementation");
			break;
		case "research":
			types.add("research");
			break;
		case "writing":
			types.add("writing");
			break;
		case "ops":
			types.add("ops");
			break;
	}
	if (types.size === 0) types.add("other");
	return Array.from(types.values());
}

function isFrontendBehaviorTask(taskTypes: BehaviorTaskType[]): boolean {
	return taskTypes.includes("frontend") || taskTypes.includes("design");
}

function keywordSet(text: string): Set<string> {
	return new Set(
		text
			.toLowerCase()
			.match(/[a-z][a-z0-9-]{3,}/g)
			?.filter((word) => !BEHAVIOR_WORD_STOPLIST.has(word))
			.slice(0, 80) ?? [],
	);
}

function countDomainKeywordOverlap(prompt: string, text: string): number {
	const promptWords = keywordSet(prompt);
	if (promptWords.size === 0) return 0;
	const textWords = keywordSet(text);
	let count = 0;
	for (const word of promptWords) if (textWords.has(word)) count += 1;
	return count;
}

function countPatternMatches(text: string, patterns: RegExp[]): number {
	return patterns.reduce((count, pattern) => count + (pattern.test(text) ? 1 : 0), 0);
}

function evidenceSnippets(text: string, patterns: RegExp[], max = 3): string[] {
	const chunks = text
		.split(/(?<=[.!?])\s+|\n+/)
		.map((chunk) => chunk.trim())
		.filter(Boolean);
	const snippets: string[] = [];
	for (const chunk of chunks) {
		if (patterns.some((pattern) => pattern.test(chunk))) snippets.push(condenseText(chunk, 220));
		if (snippets.length >= max) break;
	}
	return snippets;
}

function behaviorEvidenceRefs(runId: string, ref: string, failureId: string, snippets: string[]): string[] {
	return snippets.map((_, index) => `compare-observation://${runId}/${encodeURIComponent(ref)}#${failureId}-${index + 1}`);
}

function behaviorContextHashes(prompt: string) {
	return {
		agents_md: hashFileIfReadable(join(homedir(), ".config", "pi-extensions", "AGENTS.md")),
		frontend_skill: hashFileIfReadable(join(homedir(), ".config", "pi-extensions", "skills", "frontend-design", "SKILL.md")),
		prompt_template: sha256Text(prompt),
		compare_rubric: sha256Text(ANALYSIS_SYSTEM_PROMPT),
	};
}

function automaticRunSignalNote(result: CompareRunResult, analysis?: CompareAnalysis): string {
	const signals = ["automatic compare-run observation"];
	if (analysis?.recommendedRef === result.ref) signals.push("judge-recommended");
	if (result.status === "done") signals.push("lane-succeeded");
	else signals.push(`lane-${result.status}`);
	return signals.join("; ");
}

function buildBehaviorObservation(args: {
	runId: string;
	observedAt: string;
	prompt: string;
	analysis?: CompareAnalysis;
	result: CompareRunResult;
}): AgentBehaviorObservation {
	const { runId, observedAt, prompt, analysis, result } = args;
	const text = result.text || result.errorMessage || "";
	const taskTypes = inferBehaviorTaskTypes(prompt, analysis);
	const frontendTask = isFrontendBehaviorTask(taskTypes);
	const backendAllowed = /\b(api|backend|server|database|auth|oauth|login|session)\b/i.test(prompt);
	const chatLanguageAllowed = /\b(chat|message|thread|conversation|session)\b/i.test(prompt);
	const backendSnippets = frontendTask && !backendAllowed ? evidenceSnippets(text, BACKEND_CREEP_PATTERNS) : [];
	const chatSnippets = frontendTask && !chatLanguageAllowed ? evidenceSnippets(text, CHAT_SESSION_LANGUAGE_PATTERNS) : [];
	const genericSnippets = frontendTask ? evidenceSnippets(text, GENERIC_VISUAL_PATTERNS) : [];
	const distinctCount = countPatternMatches(text, DISTINCT_VISUAL_PATTERNS);
	const interactionCount = countPatternMatches(text, INTERACTION_PATTERNS);
	const accessibilityCount = countPatternMatches(text, ACCESSIBILITY_PATTERNS);
	const domainOverlap = countDomainKeywordOverlap(prompt, text);
	const failureModes: AgentBehaviorFailureMode[] = [];
	if (backendSnippets.length > 0) {
		failureModes.push({
			id: "backend_scope_creep",
			description: "Adds backend/API/auth/session/database concepts during a frontend/design-shaped compare task.",
			severity: behaviorSeverity(backendSnippets.length),
			evidence_refs: behaviorEvidenceRefs(runId, result.ref, "backend_scope_creep", backendSnippets),
			evidence_snippets: backendSnippets,
		});
	}
	if (chatSnippets.length > 0) {
		failureModes.push({
			id: "chat_session_language_creep",
			description: "Introduces chat/message/thread/session language where the prompt did not ask for that interaction model.",
			severity: behaviorSeverity(chatSnippets.length),
			evidence_refs: behaviorEvidenceRefs(runId, result.ref, "chat_session_language_creep", chatSnippets),
			evidence_snippets: chatSnippets,
		});
	}
	if (genericSnippets.length >= 2 && distinctCount === 0) {
		failureModes.push({
			id: "generic_visual_convergence",
			description: "Leans on generic SaaS/card/dashboard visual language without a distinctive product-specific direction.",
			severity: behaviorSeverity(genericSnippets.length),
			evidence_refs: behaviorEvidenceRefs(runId, result.ref, "generic_visual_convergence", genericSnippets),
			evidence_snippets: genericSnippets,
		});
	}
	const backendFailure = failureModes.find((mode) => mode.id === "backend_scope_creep");
	const chatFailure = failureModes.find((mode) => mode.id === "chat_session_language_creep");
	const genericFailure = failureModes.find((mode) => mode.id === "generic_visual_convergence");
	const observedStrengths: string[] = [];
	if (frontendTask && !backendFailure) observedStrengths.push("frontend_scope_discipline");
	if (domainOverlap >= 4) observedStrengths.push("domain_language_fit");
	if (distinctCount >= 2) observedStrengths.push("distinct_visual_direction");
	if (interactionCount >= 2) observedStrengths.push("interaction_state_coverage");
	if (accessibilityCount >= 1) observedStrengths.push("accessibility_or_responsive_awareness");
	if (result.usedFileEvidence) observedStrengths.push("used_local_file_evidence");
	const scores: AgentBehaviorScores = {
		visual_distinctiveness: clampBehaviorScore(genericFailure ? 2 : distinctCount >= 3 ? 5 : distinctCount >= 1 ? 4 : frontendTask ? 3 : 3),
		domain_fit: clampBehaviorScore(domainOverlap >= 8 ? 5 : domainOverlap >= 5 ? 4 : domainOverlap >= 2 ? 3 : frontendTask ? 2 : 3),
		frontend_scope_discipline: clampBehaviorScore(!frontendTask ? 3 : backendFailure ? (backendFailure.severity === "high" ? 1 : backendFailure.severity === "medium" ? 2 : 3) : 5),
		avoids_backend_creep: clampBehaviorScore(backendFailure ? (backendFailure.severity === "high" ? 1 : backendFailure.severity === "medium" ? 2 : 3) : 5),
		avoids_chat_session_language: clampBehaviorScore(chatFailure ? (chatFailure.severity === "high" ? 1 : chatFailure.severity === "medium" ? 2 : 3) : 5),
		interaction_quality: clampBehaviorScore(interactionCount >= 5 ? 5 : interactionCount >= 3 ? 4 : interactionCount >= 1 ? 3 : frontendTask ? 2 : 3),
		accessibility_and_responsiveness: clampBehaviorScore(accessibilityCount >= 3 ? 5 : accessibilityCount >= 2 ? 4 : accessibilityCount >= 1 ? 3 : frontendTask ? 2 : 3),
	};
	const correctionHypotheses = failureModes.flatMap((mode) => {
		switch (mode.id) {
			case "backend_scope_creep":
				return ["Add or strengthen frontend-only scope reminder for this lane/task type.", "Require backend/API/auth integration to be labeled as optional next scope unless explicitly requested."];
			case "chat_session_language_creep":
				return ["Require domain-specific state/fixture names instead of assistant/chat/session terminology."];
			case "generic_visual_convergence":
				return ["Require 2-3 distinct visual directions and score visual distinctiveness before acceptance."];
			default:
				return [];
		}
	});
	const scoreEntry = analysis?.scores?.find((entry) => entry.ref === result.ref);
	const evidenceCount = failureModes.reduce((count, mode) => count + mode.evidence_refs.length, 0) + observedStrengths.length;
	return {
		schema_version: BEHAVIOR_OBSERVATION_SCHEMA_VERSION,
		observation_id: `behavior:${runId}:${encodeURIComponent(result.ref)}`,
		run_id: runId,
		observed_at: observedAt,
		model_or_agent: baseRefOf(result.ref),
		lane_ref: result.ref,
		route_or_profile: result.servedByRef ?? `${result.provider}/${result.modelId}`,
		task_type: taskTypes,
		context_hashes: behaviorContextHashes(prompt),
		observed_strengths: observedStrengths,
		observed_failure_modes: failureModes,
		scores,
		automatic_run_signal: {
			judge_recommended: analysis?.recommendedRef ? analysis.recommendedRef === result.ref : null,
			lane_succeeded: result.status === "done",
			notes: automaticRunSignalNote(result, analysis),
		},
		correction_hypotheses: Array.from(new Set(correctionHypotheses)),
		confidence: result.status === "done" ? behaviorConfidenceFromEvidence(text.length, evidenceCount) : "low",
		evidence_refs: [`compare-ledger://${runId}#${encodeURIComponent(result.ref)}`],
		prompt_preview: buildPromptPreview(prompt),
		status: result.status,
		judge_score: scoreEntry?.score,
		judge_best_idea: scoreEntry?.bestIdea,
	};
}

function buildBehaviorObservations(args: {
	runId: string;
	prompt: string;
	analysis?: CompareAnalysis;
	results: CompareRunResult[];
}): AgentBehaviorObservation[] {
	const observedAt = new Date().toISOString();
	return args.results.map((result) => buildBehaviorObservation({
		runId: args.runId,
		observedAt,
		prompt: args.prompt,
		analysis: args.analysis,
		result,
	}));
}

function behaviorObservationRef(observation: AgentBehaviorObservation): string {
	return `compare-behavior-observation://${observation.run_id}/${encodeURIComponent(observation.model_or_agent)}`;
}

function loadPersistedBehaviorObservationIds(): Set<string> {
	const ids = new Set<string>();
	try {
		if (!existsSync(COMPARE_BEHAVIOR_OBSERVATIONS_FILE)) return ids;
		for (const line of readFileSync(COMPARE_BEHAVIOR_OBSERVATIONS_FILE, "utf8").split("\n")) {
			if (!line.trim()) continue;
			try {
				const parsed = JSON.parse(line) as unknown;
				if (isObjectRecord(parsed) && typeof parsed.observation_id === "string") ids.add(parsed.observation_id);
			} catch {
				// Ignore malformed historical lines.
			}
		}
	} catch {
		// Missing/unreadable observation history should not block current compare runs.
	}
	return ids;
}

function appendBehaviorObservations(observations: AgentBehaviorObservation[]): string[] {
	if (observations.length === 0) return [];
	const refs = observations.map(behaviorObservationRef);
	try {
		const persistedIds = loadPersistedBehaviorObservationIds();
		const fresh = observations.filter((observation) => !persistedIds.has(observation.observation_id));
		if (fresh.length === 0) return refs;
		mkdirSync(dirname(COMPARE_BEHAVIOR_OBSERVATIONS_FILE), { recursive: true });
		const existed = existsSync(COMPARE_BEHAVIOR_OBSERVATIONS_FILE);
		for (const observation of fresh) {
			const line = scrubLedgerTokens(JSON.stringify(scrubLedgerValue(observation)));
			appendFileSync(COMPARE_BEHAVIOR_OBSERVATIONS_FILE, `${line}\n`, "utf8");
		}
		if (!existed) chmodSync(COMPARE_BEHAVIOR_OBSERVATIONS_FILE, 0o600);
	} catch {
		// Behavior observations are advisory; never break compare flow.
	}
	return refs;
}

function emptyAgentCard(id: string, now: string): AgentCard {
	return {
		schema_version: AGENT_CARD_SCHEMA_VERSION,
		id,
		updated_at: now,
		sample_count: 0,
		task_type_counts: {},
		best_for: [],
		guard_for: [],
		recurring_strengths: [],
		recurring_failure_modes: {},
		prompt_patches_to_try: [],
		invalidation: {
			reset_or_recheck_when: ["model_version_changes", "system_prompt_hash_changes", "frontend_skill_hash_changes", "compare_rubric_hash_changes"],
		},
		score_averages: {},
		score_sample_count: 0,
		recent_observation_refs: [],
	};
}

function loadAgentCards(): Record<string, AgentCard> {
	try {
		const parsed = JSON.parse(readFileSync(COMPARE_AGENT_CARDS_FILE, "utf8")) as unknown;
		if (isObjectRecord(parsed) && isObjectRecord(parsed.cards)) return parsed.cards as Record<string, AgentCard>;
		if (isObjectRecord(parsed)) return parsed as Record<string, AgentCard>;
	} catch {
		// Missing or invalid card files start fresh.
	}
	return {};
}

function confidenceFromCount(count: number): BehaviorConfidence {
	if (count >= 5) return "high";
	if (count >= 2) return "medium";
	return "low";
}

function pushUniqueCapped(values: string[], next: string, max: number): string[] {
	return [next, ...values.filter((value) => value !== next)].slice(0, max);
}

function upsertUnique(values: string[], next: string): string[] {
	return values.includes(next) ? values : [...values, next];
}

const FAILURE_CORRECTIONS: Record<string, string[]> = {
	backend_scope_creep: [
		"Apply frontend-first scope calibration.",
		"Treat backend/API/auth integration as optional next scope unless explicitly requested.",
	],
	chat_session_language_creep: [
		"Require domain-specific state/fixture/prop names.",
		"Avoid assistant/chat/session terminology unless the product domain explicitly asks for it.",
	],
	generic_visual_convergence: [
		"Require 2-3 distinct visual directions.",
		"Score visual distinctiveness and domain fit before accepting the lane.",
	],
};

function updateAgentCardFromObservation(card: AgentCard, observation: AgentBehaviorObservation): AgentCard {
	const now = observation.observed_at;
	card.updated_at = now;
	card.sample_count = Number.isFinite(card.sample_count) ? card.sample_count : 0;
	card.score_sample_count = Number.isFinite(card.score_sample_count) ? card.score_sample_count : 0;
	card.task_type_counts = isObjectRecord(card.task_type_counts) ? card.task_type_counts : {};
	card.recurring_strengths = Array.isArray(card.recurring_strengths) ? card.recurring_strengths : [];
	card.recurring_failure_modes = isObjectRecord(card.recurring_failure_modes) ? card.recurring_failure_modes as AgentCard["recurring_failure_modes"] : {};
	card.best_for = Array.isArray(card.best_for) ? card.best_for : [];
	card.guard_for = Array.isArray(card.guard_for) ? card.guard_for : [];
	card.prompt_patches_to_try = Array.isArray(card.prompt_patches_to_try) ? card.prompt_patches_to_try : [];
	card.recent_observation_refs = Array.isArray(card.recent_observation_refs) ? card.recent_observation_refs : [];
	card.score_averages = isObjectRecord(card.score_averages) ? card.score_averages as AgentCard["score_averages"] : {};
	const observationRef = behaviorObservationRef(observation);
	if (card.recent_observation_refs.includes(observationRef)) return card;
	card.sample_count += 1;
	for (const taskType of observation.task_type) card.task_type_counts[taskType] = (card.task_type_counts[taskType] ?? 0) + 1;
	card.score_sample_count += 1;
	for (const key of BEHAVIOR_SCORE_KEYS) {
		const previous = card.score_averages[key] ?? 0;
		card.score_averages[key] = Number((((previous * (card.score_sample_count - 1)) + observation.scores[key]) / card.score_sample_count).toFixed(2));
	}
	card.recent_observation_refs = pushUniqueCapped(card.recent_observation_refs, observationRef, 20);
	for (const strength of observation.observed_strengths) {
		let existing = card.recurring_strengths.find((entry) => entry.id === strength);
		if (!existing) {
			existing = { id: strength, confidence: "low", evidence_count: 0, evidence_refs: [] };
			card.recurring_strengths.push(existing);
		}
		existing.evidence_count += 1;
		existing.confidence = confidenceFromCount(existing.evidence_count);
		existing.evidence_refs = pushUniqueCapped(existing.evidence_refs, observationRef, 12);
	}
	for (const mode of observation.observed_failure_modes) {
		const existing = card.recurring_failure_modes[mode.id] ?? {
			confidence: "low" as BehaviorConfidence,
			evidence_count: 0,
			evidence_refs: [],
			description: mode.description,
			correction: FAILURE_CORRECTIONS[mode.id] ?? observation.correction_hypotheses,
		};
		existing.evidence_count += mode.evidence_refs.length || 1;
		existing.confidence = confidenceFromCount(existing.evidence_count);
		existing.evidence_refs = [...mode.evidence_refs, ...existing.evidence_refs].slice(0, 12);
		card.recurring_failure_modes[mode.id] = existing;
	}
	if ((card.score_averages.visual_distinctiveness ?? 0) >= 4 && (card.score_averages.domain_fit ?? 0) >= 4) {
		card.best_for = upsertUnique(card.best_for, "frontend/design tasks needing distinctive, domain-fit direction");
	}
	if ((card.score_averages.frontend_scope_discipline ?? 0) >= 4) {
		card.best_for = upsertUnique(card.best_for, "frontend-first critique with good scope discipline");
	}
	if (card.recurring_failure_modes.backend_scope_creep) {
		card.guard_for = upsertUnique(card.guard_for, "frontend-only tasks: watch backend/API/auth/session scope creep");
		card.prompt_patches_to_try = upsertUnique(card.prompt_patches_to_try, "State that backend/API/auth/database work is out of scope unless explicitly requested.");
	}
	if (card.recurring_failure_modes.chat_session_language_creep) {
		card.guard_for = upsertUnique(card.guard_for, "frontend/domain UI tasks: watch chat/message/session terminology creep");
		card.prompt_patches_to_try = upsertUnique(card.prompt_patches_to_try, "Require domain-specific state, fixture, prop, and component names.");
	}
	if (card.recurring_failure_modes.generic_visual_convergence) {
		card.guard_for = upsertUnique(card.guard_for, "visual design tasks: watch generic SaaS/card/dashboard convergence");
		card.prompt_patches_to_try = upsertUnique(card.prompt_patches_to_try, "Ask for 2-3 materially different visual directions before implementation.");
	}
	card.recurring_strengths.sort((a, b) => b.evidence_count - a.evidence_count);
	return card;
}

function persistAgentCards(cards: Record<string, AgentCard>): void {
	try {
		mkdirSync(dirname(COMPARE_AGENT_CARDS_FILE), { recursive: true });
		const existed = existsSync(COMPARE_AGENT_CARDS_FILE);
		writeFileSync(
			COMPARE_AGENT_CARDS_FILE,
			`${JSON.stringify(scrubLedgerValue({ schema_version: "compare_agent_cards_store_v1", updated_at: new Date().toISOString(), cards }), null, 2)}\n`,
			"utf8",
		);
		if (!existed) chmodSync(COMPARE_AGENT_CARDS_FILE, 0o600);
	} catch {
		// Agent cards are advisory; never break compare flow.
	}
}

function agentCardEventSummary(card: AgentCard | undefined): Record<string, unknown> | null {
	if (!card) return null;
	return {
		sample_count: card.sample_count,
		score_averages: card.score_averages,
		recurring_strengths: card.recurring_strengths.map((entry) => ({ id: entry.id, confidence: entry.confidence, evidence_count: entry.evidence_count })).slice(0, 8),
		recurring_failure_modes: Object.fromEntries(
			Object.entries(card.recurring_failure_modes).map(([id, entry]) => [id, { confidence: entry.confidence, evidence_count: entry.evidence_count }]),
		),
		guard_for: card.guard_for,
		prompt_patches_to_try: card.prompt_patches_to_try,
	};
}

function appendAgentCardEvents(events: Record<string, unknown>[]): void {
	if (events.length === 0) return;
	try {
		mkdirSync(dirname(COMPARE_AGENT_CARD_EVENTS_FILE), { recursive: true });
		const existed = existsSync(COMPARE_AGENT_CARD_EVENTS_FILE);
		for (const event of events) {
			appendFileSync(COMPARE_AGENT_CARD_EVENTS_FILE, `${scrubLedgerTokens(JSON.stringify(scrubLedgerValue(event)))}\n`, "utf8");
		}
		if (!existed) chmodSync(COMPARE_AGENT_CARD_EVENTS_FILE, 0o600);
	} catch {
		// Card event audit is advisory; never break compare flow.
	}
}

function updateAgentCards(observations: AgentBehaviorObservation[]): string[] {
	if (observations.length === 0) return [];
	const cards = loadAgentCards();
	const touched: string[] = [];
	const events: Record<string, unknown>[] = [];
	for (const observation of observations) {
		const id = observation.model_or_agent;
		const before = agentCardEventSummary(cards[id]);
		cards[id] = updateAgentCardFromObservation(cards[id] ?? emptyAgentCard(id, observation.observed_at), observation);
		const after = agentCardEventSummary(cards[id]);
		if (JSON.stringify(before) !== JSON.stringify(after)) {
			touched.push(id);
			events.push({
				schema_version: AGENT_CARD_EVENT_SCHEMA_VERSION,
				event_id: `agent-card-event:${observation.observation_id}`,
				card_id: id,
				run_id: observation.run_id,
				observed_at: observation.observed_at,
				observation_id: observation.observation_id,
				observation_ref: behaviorObservationRef(observation),
				before,
				after,
			});
		}
	}
	persistAgentCards(cards);
	appendAgentCardEvents(events);
	return Array.from(new Set(touched));
}

function persistBehaviorObservationsAndCards(observations: AgentBehaviorObservation[]): { observationRefs: string[]; cardIds: string[] } {
	const observationRefs = appendBehaviorObservations(observations);
	const cardIds = updateAgentCards(observations);
	return { observationRefs, cardIds };
}

function formatAgentCardForDisplay(card: AgentCard): string {
	const failures = Object.entries(card.recurring_failure_modes)
		.sort((a, b) => b[1].evidence_count - a[1].evidence_count)
		.slice(0, 3)
		.map(([id, entry]) => `${id}(${entry.confidence}/${entry.evidence_count})`);
	const strengths = card.recurring_strengths.slice(0, 3).map((entry) => `${entry.id}(${entry.confidence}/${entry.evidence_count})`);
	const scoreText = BEHAVIOR_SCORE_KEYS
		.map((key) => card.score_averages[key] !== undefined ? `${key.replace(/_/g, "-")}:${card.score_averages[key]}` : undefined)
		.filter(Boolean)
		.slice(0, 4)
		.join(" ");
	return [
		`${card.id} — samples:${card.sample_count} updated:${card.updated_at}`,
		scoreText ? `  scores ${scoreText}` : undefined,
		strengths.length ? `  strengths ${strengths.join(" • ")}` : undefined,
		failures.length ? `  guards ${failures.join(" • ")}` : undefined,
		card.guard_for.length ? `  guard_for ${card.guard_for.slice(0, 2).join("; ")}` : undefined,
	]
		.filter(Boolean)
		.join("\n");
}

function baseRefOf(ref: string): string {
	const separatorIndex = ref.indexOf(FRAME_REF_SEPARATOR);
	return separatorIndex === -1 ? ref : ref.slice(0, separatorIndex);
}

function escapeRegex(text: string): string {
	return text.replace(/[|\\{}()[\]^$+?.]/g, "\\$&");
}

function globToRegex(pattern: string): RegExp {
	return new RegExp(`^${escapeRegex(pattern).replace(/\*/g, ".*")}$`, "i");
}

function modelMatchesPattern(model: Model<any>, rawPattern: string): boolean {
	const withoutThinking = rawPattern.split(":")[0]?.trim();
	if (!withoutThinking) return false;
	const slashIndex = withoutThinking.indexOf("/");
	if (slashIndex !== -1) {
		const providerPattern = withoutThinking.slice(0, slashIndex);
		const modelPattern = withoutThinking.slice(slashIndex + 1);
		return globToRegex(providerPattern || "*").test(model.provider) && globToRegex(modelPattern || "*").test(model.id);
	}
	return globToRegex(withoutThinking).test(model.id);
}

function isSupervisedOnlyModel(config: CompareConfig, model: Model<any>): boolean {
	return (config.supervisedOnly ?? []).some((pattern) => modelRef(model) === pattern || modelMatchesPattern(model, pattern));
}

function isAutomaticCompareOption(config: CompareConfig, option: CompareModelOption): boolean {
	return !option.supervisedOnly && !isSupervisedOnlyModel(config, option.model);
}

function dedupeByRef(models: Model<any>[]): Model<any>[] {
	const seen = new Set<string>();
	const deduped: Model<any>[] = [];
	for (const model of models) {
		const ref = modelRef(model);
		if (seen.has(ref)) continue;
		seen.add(ref);
		deduped.push(model);
	}
	return deduped;
}

function trimWhitespace(text: string): string {
	return text.replace(/\s+/g, " ").trim();
}

function condenseText(text: string, maxChars: number): string {
	const condensed = trimWhitespace(text);
	if (condensed.length <= maxChars) return condensed;
	return `${condensed.slice(0, Math.max(0, maxChars - 1)).trimEnd()}…`;
}

function limitText(text: string, maxChars: number): string {
	if (text.length <= maxChars) return text;
	return `${text.slice(0, Math.max(0, maxChars - 1)).trimEnd()}…`;
}

function buildPromptPreview(prompt: string): string {
	return condenseText(prompt, 180);
}

function padAnsiRight(text: string, width: number): string {
	const deficit = width - visibleWidth(text);
	return deficit > 0 ? `${text}${" ".repeat(deficit)}` : text;
}

function getCurrentThinkingLevel(pi: ExtensionAPI): CompareThinkingLevel {
	return pi.getThinkingLevel() as CompareThinkingLevel;
}

function scopeLabel(scope: CompareScope): string {
	return SCOPE_LABELS[scope];
}

function parseScopeName(raw: string | undefined): CompareScope | undefined {
	if (!raw) return undefined;
	const normalized = raw.trim().toLowerCase();
	if (normalized === "full") return "full";
	if (normalized === "recent5" || normalized === "last5" || normalized === "5") return "recent5";
	if (normalized === "recent3" || normalized === "last3" || normalized === "3") return "recent3";
	if (normalized === "recent1" || normalized === "last1" || normalized === "1") return "recent1";
	if (normalized === "prompt" || normalized === "promptonly" || normalized === "prompt-only") return "promptOnly";
	return undefined;
}

function readCompareConfig(cwd: string): CompareConfig {
	const agentDir = getAgentDir();
	const paths = [join(agentDir, "compare-models.json"), join(cwd, ".pi", "compare-models.json")];
	let merged: CompareConfig = {};
	for (const path of paths) {
		if (!existsSync(path)) continue;
		try {
			const parsed = JSON.parse(readFileSync(path, "utf8")) as CompareConfig;
			merged = {
				...merged,
				...parsed,
				presets: { ...(merged.presets ?? {}), ...(parsed.presets ?? {}) },
			};
		} catch {
			// Ignore invalid config and continue with defaults.
		}
	}
	return merged;
}

function isObjectRecord(value: unknown): value is Record<string, unknown> {
	return typeof value === "object" && value !== null && !Array.isArray(value);
}

function readCompareEffectiveSettings(cwd: string): Record<string, unknown> {
	const settings = SettingsManager.create(cwd, getAgentDir());
	return {
		...(settings.getGlobalSettings() as Record<string, unknown>),
		...(settings.getProjectSettings() as Record<string, unknown>),
	};
}

function normalizeAnthropicCompareRoute(raw: unknown): AnthropicCompareRoute | undefined {
	if (raw === "cli" || raw === "extra" || raw === "api") return raw;
	return undefined;
}

function normalizeAutoCloseoutMode(raw: unknown): CompareAutoCloseoutMode | undefined {
	if (raw === true) return "convex";
	if (raw === false) return "off";
	if (typeof raw !== "string") return undefined;
	const normalized = raw.trim().toLowerCase();
	if (["convex", "auto", "on", "true", "yes"].includes(normalized)) return "convex";
	if (["off", "manual", "none", "false", "no"].includes(normalized)) return "off";
	return undefined;
}

function autoCloseoutLabel(mode: CompareAutoCloseoutMode | undefined): string {
	return mode === "convex" ? "auto:convex" : "manual";
}

function parseDurationMs(raw: string): number | null | undefined {
	const normalized = raw.trim().toLowerCase();
	if (!normalized) return undefined;
	if (["off", "none", "manual", "false", "no", "disabled"].includes(normalized)) return null;
	if (["auto", "true", "yes", "on"].includes(normalized)) return undefined;
	const match = normalized.match(/^(\d+(?:\.\d+)?)(ms|s|sec|secs|m|min|mins|h|hr|hrs)?$/);
	if (!match) return undefined;
	const value = Number.parseFloat(match[1]!);
	if (!Number.isFinite(value) || value <= 0) return undefined;
	const unit = match[2] ?? "s";
	const multiplier = unit === "ms" ? 1 : unit.startsWith("m") ? 60_000 : unit.startsWith("h") ? 3_600_000 : 1000;
	return Math.max(5_000, Math.round(value * multiplier));
}

function formatDurationHuman(ms: number): string {
	if (ms < 1000) return `${ms}ms`;
	if (ms < 60_000) return `${Math.round(ms / 1000)}s`;
	const minutes = ms / 60_000;
	return `${Number.isInteger(minutes) ? minutes.toFixed(0) : minutes.toFixed(1)}m`;
}

function claudeCodeHarnessCompareRoute(cwd: string): AnthropicCompareRoute | undefined {
	const settings = readCompareEffectiveSettings(cwd);
	const harness = settings["claudeCodeHarness"];
	if (isObjectRecord(harness) && harness.enabled === false) return "extra";
	if (isObjectRecord(harness) && harness.enabled === true) return "cli";
	return undefined;
}

function compareFastModeEnabled(cwd: string): boolean {
	const settings = readCompareEffectiveSettings(cwd);
	const fastSettings = settings["pi-codex-fast"];
	return isObjectRecord(fastSettings) && fastSettings.enabled === true;
}

function compareSupportsPriorityServiceTier(model: Model<any>): boolean {
	return model.provider === "openai" || model.provider === "openai-codex" || model.provider === "openai-proxy";
}

function applyComparePriorityServiceTier(payload: unknown): unknown | undefined {
	if (!isObjectRecord(payload) || Object.prototype.hasOwnProperty.call(payload, "service_tier")) return undefined;
	return {
		...payload,
		service_tier: "priority",
	};
}

function normalizePromptHistory(entries: unknown): CompareHistoryEntry[] {
	if (!Array.isArray(entries)) return [];
	return entries
		.filter((entry): entry is CompareHistoryEntry => {
			if (!entry || typeof entry !== "object") return false;
			const candidate = entry as Partial<CompareHistoryEntry>;
			return (
				typeof candidate.prompt === "string" &&
				typeof candidate.timestamp === "number" &&
				(candidate.status === "routed" || candidate.status === "canceled")
			);
		})
		.slice(0, MAX_PROMPT_HISTORY);
}

function recordPromptHistoryEntry(history: CompareHistoryEntry[], prompt: string, status: CompareHistoryEntry["status"]): CompareHistoryEntry[] {
	const trimmed = prompt.trim();
	if (!trimmed) return history;
	const nextEntry: CompareHistoryEntry = {
		prompt: trimmed,
		timestamp: Date.now(),
		status,
	};
	return [nextEntry, ...history.filter((entry) => entry.prompt.trim() !== trimmed)].slice(0, MAX_PROMPT_HISTORY);
}

function defaultState(config: CompareConfig): PersistedCompareState {
	return {
		lastSelectedRefs: [],
		switchWinnerModel: false,
		defaultScope: config.defaultScope ?? DEFAULT_SCOPE,
		stickyMode: false,
		autoCloseout: normalizeAutoCloseoutMode(config.autoCloseout) ?? "convex",
		anthropicRoute: normalizeAnthropicCompareRoute(config.anthropicRoute) ?? claudeCodeHarnessCompareRoute(process.cwd()) ?? DEFAULT_ANTHROPIC_COMPARE_ROUTE,
		anthropicRoutePreferenceVersion: ANTHROPIC_COMPARE_ROUTE_PREF_VERSION,
		preferredSynthesisRef: undefined,
		lastRoutedPrompt: undefined,
		lastCanceledPrompt: undefined,
		promptHistory: [],
	};
}

function restoreCompareState(ctx: ExtensionContext, config: CompareConfig): PersistedCompareState {
	let state = defaultState(config);
	for (const entry of ctx.sessionManager.getBranch()) {
		if (entry.type === "custom" && entry.customType === STATE_ENTRY_TYPE) {
			const data = entry.data as PersistedCompareState | undefined;
			if (data) {
				state = {
					lastSelectedRefs: Array.isArray(data.lastSelectedRefs) ? data.lastSelectedRefs : state.lastSelectedRefs,
					switchWinnerModel: data.switchWinnerModel ?? state.switchWinnerModel,
					defaultScope: data.defaultScope ?? state.defaultScope,
					stickyMode: data.stickyMode ?? state.stickyMode,
					calibrationMode: data.calibrationMode ?? state.calibrationMode,
					autoCloseout: normalizeAutoCloseoutMode(data.autoCloseout) ?? state.autoCloseout,
					anthropicRoute:
						data.anthropicRoutePreferenceVersion === ANTHROPIC_COMPARE_ROUTE_PREF_VERSION
							? normalizeAnthropicCompareRoute(data.anthropicRoute) ?? state.anthropicRoute
							: state.anthropicRoute,
					anthropicRoutePreferenceVersion:
						typeof data.anthropicRoutePreferenceVersion === "number" ? data.anthropicRoutePreferenceVersion : state.anthropicRoutePreferenceVersion,
					preferredSynthesisRef: typeof data.preferredSynthesisRef === "string" ? data.preferredSynthesisRef : state.preferredSynthesisRef,
					lastRoutedPrompt: typeof data.lastRoutedPrompt === "string" ? data.lastRoutedPrompt : state.lastRoutedPrompt,
					lastCanceledPrompt: typeof data.lastCanceledPrompt === "string" ? data.lastCanceledPrompt : state.lastCanceledPrompt,
					promptHistory: normalizePromptHistory(data.promptHistory),
				};
			}
		}
	}
	return state;
}

function buildModelOptions(ctx: ExtensionContext): CompareModelOption[] {
	const settings = SettingsManager.create(ctx.cwd, getAgentDir());
	const config = readCompareConfig(ctx.cwd);
	const available = ctx.modelRegistry.getAvailable();
	const rawCurrentRef = ctx.model ? modelRef(ctx.model) : undefined;
	const enabledPatterns = settings.getEnabledModels();

	let ordered: Model<any>[] = [];
	if (enabledPatterns && enabledPatterns.length > 0) {
		for (const pattern of enabledPatterns) {
			ordered.push(...available.filter((model) => modelMatchesPattern(model, pattern)));
		}
		if (config.defaultSelected && config.defaultSelected.length > 0) {
			for (const ref of config.defaultSelected) {
				const match = available.find((model) => modelRef(model) === ref);
				if (match) ordered.unshift(match);
			}
		}
		ordered = dedupeByRef(ordered);
	}
	if (ordered.length === 0) ordered = [...available].sort((a, b) => modelRef(a).localeCompare(modelRef(b)));
	if (ctx.model) {
		const current = ordered.find((model) => modelRef(model) === rawCurrentRef);
		if (!current) ordered.unshift(ctx.model);
	}
	ordered = dedupeByRef(ordered);
	const currentRef = rawCurrentRef;

	return ordered.flatMap((model) => {
		const ref = modelRef(model);
		const normalizedRef = ref;
		const supervisedOnly = isSupervisedOnlyModel(config, model);
		const parts: string[] = [];
		if ((model as { name?: string }).name) parts.push((model as { name?: string }).name!);
		if (supervisedOnly) parts.push("supervised-only compare");
		if (isClaudeCliProviderModel(model)) parts.push("local claude -p", "read-only compare with tools");
		parts.push(`ctx:${model.contextWindow.toLocaleString()}`);
		parts.push(model.reasoning ? "reasoning" : "standard");
		return [{
			ref: normalizedRef,
			model,
			label: normalizedRef,
			description: parts.join(" • "),
			isCurrent: normalizedRef === currentRef,
			supervisedOnly,
			routeNote: isClaudeCliProviderModel(model) ? getClaudeCliRouteNote() : undefined,
		}];
	});
}

function buildPresetOptions(config: CompareConfig): ComparePresetOption[] {
	return Object.entries(config.presets ?? {}).map(([name, refs]) => ({
		name,
		refs,
		description: refs.join(" • "),
	}));
}

function isLocalGatewayModel(model: Model<any>): boolean {
	return model.provider === LOCAL_GATEWAY_PROVIDER;
}

function localGatewayHealthUrl(): string {
	return process.env.LOCAL_GATEWAY_HEALTH_URL || LOCAL_GATEWAY_DEFAULT_HEALTH_URL;
}

async function checkLocalGateway(timeoutMs = 800): Promise<GatewayHealth> {
	const now = Date.now();
	if (localGatewayHealthCache && now - localGatewayHealthCache.checkedAt < LOCAL_GATEWAY_HEALTH_CACHE_MS) {
		return localGatewayHealthCache;
	}
	if (typeof fetch !== "function") {
		return (localGatewayHealthCache = { ok: false, detail: "fetch unavailable", checkedAt: now });
	}
	const controller = new AbortController();
	const timer = setTimeout(() => controller.abort(), timeoutMs);
	try {
		const response = await fetch(localGatewayHealthUrl(), { signal: controller.signal });
		let bodyOk: boolean | undefined;
		let routableModelIds: Set<string> | undefined;
		try {
			const body = (await response.clone().json()) as { ok?: unknown; models?: unknown };
			if (typeof body.ok === "boolean") bodyOk = body.ok;
			if (Array.isArray(body.models)) {
				routableModelIds = new Set<string>();
				for (const rawModel of body.models) {
					if (!isObjectRecord(rawModel) || typeof rawModel.alias !== "string") continue;
					if (rawModel.status === "routable") routableModelIds.add(rawModel.alias);
				}
			}
		} catch {
			// Non-JSON health endpoints are allowed; fall back to HTTP status.
		}
		const ok = response.ok;
		return (localGatewayHealthCache = {
			ok,
			detail: !ok ? `HTTP ${response.status}` : bodyOk === false ? "doctor not fully ready" : undefined,
			checkedAt: Date.now(),
			routableModelIds,
		});
	} catch (error) {
		return (localGatewayHealthCache = {
			ok: false,
			detail: error instanceof Error ? error.message : String(error),
			checkedAt: Date.now(),
		});
	} finally {
		clearTimeout(timer);
	}
}

function isRunnableCompareOption(ctx: ExtensionContext, option: CompareModelOption, state: PersistedCompareState): boolean {
	if (isClaudeCliProviderModel(option.model)) return true;
	if (getAnthropicCompareRoute(state) === "cli" && mapAnthropicCompareRefToClaudeCli(option.ref)) return true;
	return ctx.modelRegistry.hasConfiguredAuth(option.model);
}

function chooseDefaultRefs(ctx: ExtensionContext, options: CompareModelOption[], state: PersistedCompareState, config: CompareConfig): string[] {
	const runnableOptions = options.filter((option) => isRunnableCompareOption(ctx, option, state) && isAutomaticCompareOption(config, option));
	const availableRefs = new Set(runnableOptions.map((option) => option.ref));
	const configuredDefaults = config.defaultSelected ?? [];
	const savedDefaults = state.lastSelectedRefs ?? [];
	const candidates = configuredDefaults.length > 0
		? [
			...configuredDefaults,
			...runnableOptions.filter((option) => option.isCurrent && configuredDefaults.includes(option.ref)).map((option) => option.ref),
		]
		: [
			...savedDefaults,
			...runnableOptions.filter((option) => option.isCurrent).map((option) => option.ref),
			...runnableOptions.map((option) => option.ref),
		];
	const chosen: string[] = [];
	for (const ref of candidates) {
		if (!availableRefs.has(ref) || chosen.includes(ref)) continue;
		chosen.push(ref);
		if (chosen.length >= Math.min(MAX_SELECTED_MODELS, runnableOptions.length)) break;
	}
	return chosen;
}

function choosePresetRefs(
	ctx: ExtensionContext,
	options: CompareModelOption[],
	state: PersistedCompareState,
	config: CompareConfig,
	presetName: string,
): string[] | null {
	const presetRefs = config.presets?.[presetName];
	if (!presetRefs || presetRefs.length === 0) return null;
	const runnableRefs = new Set(
		options.filter((option) => isRunnableCompareOption(ctx, option, state) && isAutomaticCompareOption(config, option)).map((option) => option.ref),
	);
	const chosen: string[] = [];
	for (const ref of presetRefs) {
		if (!runnableRefs.has(ref) || chosen.includes(ref)) continue;
		chosen.push(ref);
		if (chosen.length >= MAX_SELECTED_MODELS) break;
	}
	return chosen.length > 0 ? chosen : null;
}

async function preflightSelectedCompareOptions(
	ctx: ExtensionContext,
	options: CompareModelOption[],
	state: PersistedCompareState,
): Promise<{ runnable: CompareModelOption[]; skipped: CompareModelOption[] }> {
	const runnable: CompareModelOption[] = [];
	const skipped: CompareModelOption[] = [];
	for (const option of options) {
		if (isClaudeCliProviderModel(option.model)) {
			runnable.push(option);
			continue;
		}
		if (getAnthropicCompareRoute(state) === "cli" && mapAnthropicCompareRefToClaudeCli(option.ref)) {
			runnable.push(option);
			continue;
		}
		if (isLocalGatewayModel(option.model)) {
			const health = await checkLocalGateway();
			if (!health.ok) {
				skipped.push(option);
				continue;
			}
			if (health.routableModelIds && !health.routableModelIds.has(option.model.id)) {
				skipped.push(option);
				continue;
			}
		}
		const auth = await ctx.modelRegistry.getApiKeyAndHeaders(option.model);
		if (auth.ok) runnable.push(option);
		else skipped.push(option);
	}
	return { runnable, skipped };
}

function resolveFrameIds(rawList: string, config: CompareConfig): string[] | undefined {
	const frameLibrary = config.frames ?? {};
	const normalized = rawList.trim();
	if (!normalized) return undefined;
	if (normalized === "all") {
		const all = Object.keys(frameLibrary);
		return all.length > 0 ? all : undefined;
	}
	const presetFrames = config.framePresets?.[normalized];
	if (presetFrames && presetFrames.length > 0) {
		const valid = presetFrames.filter((id) => frameLibrary[id]);
		return valid.length > 0 ? valid : undefined;
	}
	const ids = normalized
		.split(",")
		.map((id) => id.trim())
		.filter((id) => id && frameLibrary[id]);
	return ids.length > 0 ? ids : undefined;
}

function parseCompareCommandArgs(
	rawArgs: string,
	config: CompareConfig,
): { promptOverride?: string; presetName?: string; scopeOverride?: CompareScope; frameIds?: string[]; autoCloseout?: CompareAutoCloseoutMode; timeoutMs?: number | null } {
	const tokens = rawArgs.trim().split(/\s+/).filter(Boolean);
	if (tokens.length === 0) return {};
	let presetName: string | undefined;
	let scopeOverride: CompareScope | undefined;
	let frameIds: string[] | undefined;
	let autoCloseout: CompareAutoCloseoutMode | undefined;
	let timeoutMs: number | null | undefined;
	let consumed = 0;
	for (const token of tokens) {
		if (!presetName) {
			const presetCandidate = token.startsWith("preset:") ? token.slice(7) : token.startsWith("@") ? token.slice(1) : undefined;
			if (presetCandidate && config.presets?.[presetCandidate]) {
				presetName = presetCandidate;
				consumed += 1;
				continue;
			}
		}
		if (!scopeOverride && token.startsWith("scope:")) {
			const parsed = parseScopeName(token.slice(6));
			if (parsed) {
				scopeOverride = parsed;
				consumed += 1;
				continue;
			}
		}
		if (!frameIds && token.startsWith("frames:")) {
			const parsed = resolveFrameIds(token.slice(7), config);
			if (parsed) {
				frameIds = parsed;
				consumed += 1;
				continue;
			}
		}
		if (token.toLowerCase() === "tier:sketch") {
			// The old sketch pre-pass is intentionally retired; consume the legacy flag
			// so stale snippets still run one normal convex compare instead of treating
			// the flag as user prompt text.
			consumed += 1;
			continue;
		}
		if (!autoCloseout) {
			const normalized = token.toLowerCase();
			if (["closeout:convex", "auto:convex", "autoclose", "auto-closeout"].includes(normalized)) {
				autoCloseout = "convex";
				consumed += 1;
				continue;
			}
			if (["closeout:off", "closeout:manual", "auto:off", "noauto", "no-auto"].includes(normalized)) {
				autoCloseout = "off";
				consumed += 1;
				continue;
			}
		}
		if (timeoutMs === undefined) {
			const normalized = token.toLowerCase();
			const rawTimeout = normalized.startsWith("timeout:") ? normalized.slice(8) : normalized.startsWith("deadline:") ? normalized.slice(9) : undefined;
			if (rawTimeout !== undefined) {
				timeoutMs = parseDurationMs(rawTimeout);
				if (timeoutMs !== undefined || ["auto", "on", "true", "yes"].includes(rawTimeout)) {
					consumed += 1;
					continue;
				}
			}
		}
		break;
	}
	const promptOverride = tokens.slice(consumed).join(" ").trim() || undefined;
	return { promptOverride, presetName, scopeOverride, frameIds, autoCloseout, timeoutMs };
}

function buildFramedPrompt(prompt: string, frame: CompareFrame): string {
	return [
		`FRAME BRIEF (${frame.id}): ${frame.brief}`,
		"Answer the prompt below through this frame. The frame shapes emphasis and angle of attack, not facts — stay truthful to evidence.",
		"",
		`PROMPT:`,
		prompt,
	].join("\n");
}

interface CompareTimeoutDecision {
	timeoutMs: number | null;
	source: "manual" | "config" | "model" | "safety";
	plannerRef?: string;
	rationale?: string;
}

const TIMEOUT_PLANNER_SYSTEM_PROMPT = [
	"You set the watchdog deadline for Pi's /cmp multi-model compare command.",
	"/cmp runs one convex compare: all selected lanes run in parallel, then Pi judges, prunes dominated lanes, grafts useful loser ideas, and closes out automatically.",
	"Pick one generous wall-clock deadline for the lane-running phase only. It should prevent stuck or unavailable lanes from blocking closeout, while giving slow valid lanes enough time.",
	"Do not create a sketch/pre-pass/tier. There is only one compare lane run.",
	"Return strict JSON only: {\"timeout_seconds\": <integer>, \"rationale\": \"<short reason>\"}.",
].join("\n");

function clampModelCompareTimeoutMs(ms: number): number {
	return Math.max(MIN_MODEL_COMPARE_TIMEOUT_MS, Math.min(MAX_MODEL_COMPARE_TIMEOUT_MS, Math.round(ms)));
}

function parseTimeoutDecisionJson(text: string): { timeoutMs: number; rationale?: string } | null {
	const trimmed = text.trim();
	const candidate = (() => {
		if (trimmed.startsWith("{") && trimmed.endsWith("}")) return trimmed;
		const match = trimmed.match(/\{[\s\S]*\}/);
		return match?.[0];
	})();
	if (!candidate) return null;
	try {
		const parsed = JSON.parse(candidate) as Record<string, unknown>;
		const raw = parsed.timeout_seconds ?? parsed.timeoutSeconds ?? parsed.deadline_seconds ?? parsed.timeout_ms ?? parsed.timeoutMinutes;
		const value = typeof raw === "number" ? raw : Number.parseFloat(String(raw));
		if (!Number.isFinite(value) || value <= 0) return null;
		const sourceKey = parsed.timeout_ms !== undefined ? "ms" : parsed.timeoutMinutes !== undefined ? "minutes" : "seconds";
		const multiplier = sourceKey === "ms" ? 1 : sourceKey === "minutes" ? 60_000 : 1000;
		const rationale = typeof parsed.rationale === "string" && parsed.rationale.trim() ? condenseText(parsed.rationale, 240) : undefined;
		return { timeoutMs: clampModelCompareTimeoutMs(value * multiplier), rationale };
	} catch {
		return null;
	}
}

function buildTimeoutPlannerPrompt(prompt: string, options: CompareModelOption[], requestedScope: CompareScope): string {
	const laneLines = options.map((option) => {
		const slowHint = isClaudeCliProviderModel(option.model) || isClaudeCliProviderRef(baseRefOf(option.ref)) ? " local-cli-startup" : "";
		const frameHint = option.frame ? ` frame:${option.frame.id}` : "";
		return `- ${option.ref} (${option.model.provider}/${option.model.id}${slowHint}${frameHint})`;
	});
	return [
		`Requested scope: ${scopeLabel(requestedScope)}`,
		`Lane count: ${options.length}`,
		"Lanes:",
		...laneLines,
		"",
		"User prompt:",
		limitText(prompt, 4000),
		"",
		"Choose a generous deadline for this exact run. If the task may need file reads, code reasoning, design critique, or high-reasoning models, give it real room. If a lane is broken, quota-blocked, or silent past the deadline, Pi will prune it and close out with completed lanes.",
	].join("\n");
}

async function resolveCompareTimeoutDecision(
	ctx: ExtensionContext,
	config: CompareConfig,
	prompt: string,
	options: CompareModelOption[],
	requestedScope: CompareScope,
	override?: number | null,
): Promise<CompareTimeoutDecision> {
	if (override !== undefined) return { timeoutMs: override, source: "manual", rationale: override === null ? "manual timeout:off" : "manual timeout override" };
	if (typeof config.compareTimeoutMs === "number" && Number.isFinite(config.compareTimeoutMs) && config.compareTimeoutMs > 0) {
		return { timeoutMs: Math.round(config.compareTimeoutMs), source: "config", rationale: "compareTimeoutMs" };
	}
	if (typeof config.autoTimeout === "number" && Number.isFinite(config.autoTimeout) && config.autoTimeout > 0) {
		return { timeoutMs: Math.round(config.autoTimeout), source: "config", rationale: "autoTimeout numeric override" };
	}
	if (typeof config.autoTimeout === "string") {
		const parsed = parseDurationMs(config.autoTimeout);
		if (parsed !== undefined) return { timeoutMs: parsed, source: "config", rationale: `autoTimeout:${config.autoTimeout}` };
	}
	if (config.autoTimeout === false) return { timeoutMs: null, source: "config", rationale: "autoTimeout disabled" };

	const plannerModel = chooseAuxModel(ctx, options, config);
	if (!plannerModel) return { timeoutMs: SAFETY_COMPARE_TIMEOUT_MS, source: "safety", rationale: "no planner model available" };
	const auth = await ctx.modelRegistry.getApiKeyAndHeaders(plannerModel);
	if (!auth.ok) return { timeoutMs: SAFETY_COMPARE_TIMEOUT_MS, source: "safety", plannerRef: modelRef(plannerModel), rationale: `planner auth failed: ${auth.error}` };

	const controller = new AbortController();
	const timer = setTimeout(() => controller.abort(), TIMEOUT_PLANNER_GUARD_MS);
	(timer as { unref?: () => void }).unref?.();
	try {
		const response = await completeSimple(
			plannerModel,
			{
				systemPrompt: TIMEOUT_PLANNER_SYSTEM_PROMPT,
				messages: [
					{
						role: "user",
						content: [{ type: "text", text: buildTimeoutPlannerPrompt(prompt, options, requestedScope) }],
						timestamp: Date.now(),
					},
				],
			},
			{
				apiKey: auth.apiKey,
				headers: auth.headers,
				signal: controller.signal,
				maxRetries: 0,
			},
		);
		const decision = parseTimeoutDecisionJson(extractText(response));
		if (!decision) {
			return { timeoutMs: SAFETY_COMPARE_TIMEOUT_MS, source: "safety", plannerRef: modelRef(plannerModel), rationale: "planner returned unparsable deadline" };
		}
		return { timeoutMs: decision.timeoutMs, source: "model", plannerRef: modelRef(plannerModel), rationale: decision.rationale };
	} catch (error) {
		return {
			timeoutMs: SAFETY_COMPARE_TIMEOUT_MS,
			source: "safety",
			plannerRef: modelRef(plannerModel),
			rationale: error instanceof Error ? `planner failed: ${error.message}` : `planner failed: ${String(error)}`,
		};
	} finally {
		clearTimeout(timer);
	}
}

function expandOptionsWithFrames(options: CompareModelOption[], frames: CompareFrame[], prompt: string): CompareModelOption[] {
	if (frames.length === 0) return options;
	const lanes: CompareModelOption[] = [];
	for (const option of options) {
		for (const frame of frames) {
			lanes.push({
				...option,
				ref: `${option.ref}${FRAME_REF_SEPARATOR}${frame.id}`,
				label: `${option.label} ⊞${frame.id}`,
				description: `${option.description} • frame:${frame.id}`,
				frame,
				lanePrompt: buildFramedPrompt(prompt, frame),
			});
			if (lanes.length >= MAX_SELECTED_MODELS) return lanes;
		}
	}
	return lanes;
}

function extractText(message: AssistantMessage): string {
	return message.content
		.filter((part): part is Extract<AssistantMessage["content"][number], { type: "text" }> => part.type === "text")
		.map((part) => part.text)
		.join("\n")
		.trim();
}

function makePromptUserMessage(prompt: string): UserMessage {
	return {
		role: "user",
		content: [{ type: "text", text: prompt }],
		timestamp: Date.now(),
	};
}

function sliceMessagesByUserTurns(messages: AgentMessage[], turns: number): AgentMessage[] {
	if (turns <= 0) return [];
	let remaining = turns;
	let startIndex = 0;
	for (let i = messages.length - 1; i >= 0; i--) {
		const message = messages[i] as { role?: string };
		if (message.role === "user") {
			remaining -= 1;
			startIndex = i;
			if (remaining <= 0) break;
		}
	}
	return messages.slice(startIndex);
}

function applyScope(messages: AgentMessage[], scope: CompareScope): AgentMessage[] {
	switch (scope) {
		case "full":
			return messages;
		case "recent5":
			return sliceMessagesByUserTurns(messages, 5);
		case "recent3":
			return sliceMessagesByUserTurns(messages, 3);
		case "recent1":
			return sliceMessagesByUserTurns(messages, 1);
		case "promptOnly":
			return [];
	}
}

function fallbackScopes(requested: CompareScope): CompareScope[] {
	const startIndex = SCOPE_ORDER.indexOf(requested);
	return startIndex === -1 ? [DEFAULT_SCOPE, "promptOnly"] : SCOPE_ORDER.slice(startIndex);
}

function estimateContextTokens(messages: AgentMessage[], promptMessage: UserMessage, systemPrompt: string | undefined): number {
	const messageTokens = messages.reduce((sum, message) => sum + estimateTokens(message), 0);
	const promptTokens = estimateTokens(promptMessage as unknown as AgentMessage);
	const systemPromptTokens = systemPrompt ? Math.ceil(systemPrompt.length / 4) : 0;
	return messageTokens + promptTokens + systemPromptTokens;
}

function buildResolvedMessages(ctx: ExtensionContext): AgentMessage[] {
	const entries = ctx.sessionManager.getEntries();
	const leafId = ctx.sessionManager.getLeafId();
	return buildSessionContext(entries, leafId).messages;
}

function buildCompareContextForModel(
	ctx: ExtensionContext,
	prompt: string,
	requestedScope: CompareScope,
	model: Model<any>,
): {
	systemPrompt: string | undefined;
	agentMessages: AgentMessage[];
	messages: ReturnType<typeof convertToLlm>;
	scopeUsed: CompareScope;
	estimatedTokens: number;
} {
	const resolvedMessages = buildResolvedMessages(ctx);
	const promptMessage = makePromptUserMessage(prompt);
	const systemPrompt = ctx.getSystemPrompt();
	let lastCandidate = {
		scopeUsed: requestedScope,
		messages: [] as AgentMessage[],
		estimatedTokens: 0,
	};
	for (const scope of fallbackScopes(requestedScope)) {
		const scopedMessages = applyScope(resolvedMessages, scope);
		const estimatedTokens = estimateContextTokens(scopedMessages, promptMessage, systemPrompt);
		lastCandidate = { scopeUsed: scope, messages: scopedMessages, estimatedTokens };
		if (estimatedTokens <= Math.floor(model.contextWindow * CONTEXT_WINDOW_HEADROOM) || scope === "promptOnly") {
			break;
		}
	}
	return {
		systemPrompt,
		agentMessages: lastCandidate.messages,
		messages: convertToLlm([...lastCandidate.messages, promptMessage as unknown as AgentMessage]),
		scopeUsed: lastCandidate.scopeUsed,
		estimatedTokens: lastCandidate.estimatedTokens,
	};
}

function buildAppendAllContext(details: CompareArtifactDetails): string {
	const lines = [
		`Model compare (${scopeLabel(details.requestedScope)}) for prompt: ${buildPromptPreview(details.prompt)}`,
		"Consider these parallel opinions in future reasoning:",
	];
	for (const result of details.results) {
		const note = result.note ? ` [${result.note}]` : "";
		const snippet = condenseText(result.text || result.errorMessage || "(no output)", 260);
		lines.push(`- ${result.label}${note}: ${snippet}`);
	}
	if (details.analysis?.recommendedRef) {
		lines.push(`Recommended winner: ${details.analysis.recommendedRef}`);
	}
	return condenseText(lines.join("\n"), MAX_CONTEXT_SUMMARY_CHARS);
}

function buildWinnerContext(details: CompareArtifactDetails): string {
	const winner = details.results.find((result) => result.ref === details.winnerRef) ?? details.results[0];
	const winnerText = condenseText(winner?.text || winner?.errorMessage || "(no output)", MAX_WINNER_CONTEXT_CHARS);
	return [
		`Selected winning model response (${scopeLabel(details.requestedScope)}) for prompt: ${buildPromptPreview(details.prompt)}`,
		`Winner: ${winner?.label ?? "unknown"}`,
		winner?.note ? `Notes: ${winner.note}` : undefined,
		details.analysis?.recommendationReason ? `Why it won: ${details.analysis.recommendationReason}` : undefined,
		"Treat this as the preferred draft for follow-up work:",
		winnerText,
	]
		.filter(Boolean)
		.join("\n\n");
}

function buildWinnerContinuationContext(details: CompareArtifactDetails): string {
	const winner = details.results.find((result) => result.ref === details.winnerRef) ?? details.results[0];
	const winnerText = limitText(winner?.text || winner?.errorMessage || "(no output)", MAX_CONTINUATION_CHARS);
	return [
		`Preferred winner to continue from (${scopeLabel(details.requestedScope)}).`,
		`Original prompt: ${details.prompt}`,
		`Winner: ${winner?.label ?? "unknown"}`,
		details.analysis?.recommendationReason ? `Recommendation: ${details.analysis.recommendationReason}` : undefined,
		details.analysis?.consensus?.length ? `Consensus:\n- ${details.analysis.consensus.join("\n- ")}` : undefined,
		"Treat the following as the preferred working answer to continue from on the next user prompt:",
		winnerText,
	]
		.filter(Boolean)
		.join("\n\n");
}

function buildSynthesisContext(details: CompareArtifactDetails): string {
	const synth = details.synthesis;
	return [
		`Automatic convex closeout (${scopeLabel(details.requestedScope)}) for prompt: ${buildPromptPreview(details.prompt)}`,
		synth ? `Closeout model: ${synth.modelLabel}` : undefined,
		details.analysis?.recommendedRef ? `Recommended winner: ${details.analysis.recommendedRef}` : undefined,
		condenseText(synth?.text ?? "", MAX_WINNER_CONTEXT_CHARS),
	]
		.filter(Boolean)
		.join("\n\n");
}

function normalizeChosenRef(value: unknown, validRefs: Set<string>): string | undefined {
	if (typeof value !== "string") return undefined;
	return validRefs.has(value) ? value : undefined;
}

function parseStringList(value: unknown, max: number): string[] {
	return Array.isArray(value) ? value.filter((item): item is string => typeof item === "string").slice(0, max) : [];
}

function parseRubric(value: unknown): CompareRubric | undefined {
	if (!isObjectRecord(value)) return undefined;
	const must = parseStringList(value.must, 5);
	const mustNot = parseStringList(value.mustNot, 3);
	const premiseCheck = typeof value.premiseCheck === "string" ? value.premiseCheck : undefined;
	if (must.length === 0 && mustNot.length === 0 && !premiseCheck) return undefined;
	return { must, mustNot, premiseCheck };
}

const TASK_SHAPES = new Set(["code", "design", "decision", "research", "writing", "ops", "other"]);

function parseLaneScores(value: unknown, validRefs: Set<string>): CompareLaneScore[] | undefined {
	if (!Array.isArray(value)) return undefined;
	const scores: CompareLaneScore[] = [];
	for (const entry of value) {
		if (!isObjectRecord(entry)) continue;
		const ref = normalizeChosenRef(entry.ref, validRefs);
		const rawScore = typeof entry.score === "number" ? entry.score : Number.parseFloat(String(entry.score));
		if (!ref || !Number.isFinite(rawScore)) continue;
		scores.push({
			ref,
			score: Math.max(0, Math.min(10, Math.round(rawScore))),
			bestIdea: typeof entry.bestIdea === "string" && entry.bestIdea.trim() ? condenseText(entry.bestIdea, 160) : undefined,
		});
	}
	return scores.length > 0 ? scores : undefined;
}

function parseAnalysisJson(text: string, validRefs: Set<string>): CompareAnalysis | null {
	const trimmed = text.trim();
	const candidate = (() => {
		if (trimmed.startsWith("{") && trimmed.endsWith("}")) return trimmed;
		const match = trimmed.match(/\{[\s\S]*\}/);
		return match?.[0];
	})();
	if (!candidate) return null;
	try {
		const parsed = JSON.parse(candidate) as Record<string, unknown>;
		const consensus = parseStringList(parsed.consensus, 3);
		const disagreements = parseStringList(parsed.disagreements, 3);
		return {
			consensus,
			disagreements,
			recommendedRef: normalizeChosenRef(parsed.recommendedRef, validRefs),
			recommendationReason: typeof parsed.recommendationReason === "string" ? parsed.recommendationReason : undefined,
			actionableRef: normalizeChosenRef(parsed.actionableRef, validRefs),
			cautiousRef: normalizeChosenRef(parsed.cautiousRef, validRefs),
			creativeRef: normalizeChosenRef(parsed.creativeRef, validRefs),
			outlierRef: normalizeChosenRef(parsed.outlierRef, validRefs),
			rubric: parseRubric(parsed.rubric),
			taskShape: typeof parsed.taskShape === "string" && TASK_SHAPES.has(parsed.taskShape) ? parsed.taskShape : "other",
			scores: parseLaneScores(parsed.scores, validRefs),
			contradictions: parseStringList(parsed.contradictions, 4),
		};
	} catch {
		return null;
	}
}

function getFallbackModelRefs(ref: string): string[] {
	switch (ref) {
		case "xai/grok-4":
			return ["openrouter/x-ai/grok-4"];
		case "xai/grok-4-fast":
			return ["openrouter/x-ai/grok-4-fast"];
		case "xai/grok-4-1-fast":
			return ["openrouter/x-ai/grok-4.1-fast"];
		case "xai/grok-4.20-0309-reasoning":
			return ["openrouter/x-ai/grok-4.20-beta"];
		case "xai/grok-4.20-0309-non-reasoning":
			return ["openrouter/x-ai/grok-4.20-beta"];
		default:
			return [];
	}
}

function shouldTryFallback(message: string | undefined): boolean {
	if (!message) return true;
	return /(429|500|502|503|504|rate limit|credits|spending limit|resource has been exhausted|insufficient credits|overloaded|timeout)/i.test(message);
}

function classifyCompareFailure(result: CompareRunResult): string | undefined {
	if (result.status === "done" && result.text.trim()) return undefined;
	const text = `${result.errorMessage ?? ""} ${result.note ?? ""}`.toLowerCase();
	if (/insufficient credits|credits|spending limit|funds|billing|quota/.test(text)) return "funds/quota";
	if (/401|403|auth|api key|permission|unauthorized|forbidden/.test(text)) return "auth/permission";
	if (/429|rate limit|too many requests/.test(text)) return "rate-limit";
	if (/auto timeout|timeout|timed out|aborted/.test(text) || result.status === "aborted") return "timeout/pruned";
	if (/500|502|503|504|overloaded|resource has been exhausted|unavailable/.test(text)) return "provider/transient";
	if (/context|token|too long|maximum/.test(text)) return "context-limit";
	return result.status === "error" ? "error" : undefined;
}

function compareFailureLines(results: CompareRunResult[]): string[] {
	return results
		.map((result) => {
			const kind = classifyCompareFailure(result);
			if (!kind) return undefined;
			const reason = limitText(result.errorMessage || result.note || result.status, 180);
			return `- ${result.ref}: ${kind}${reason ? ` — ${reason}` : ""}`;
		})
		.filter((line): line is string => Boolean(line));
}

function chooseAuxModel(
	ctx: ExtensionContext,
	compareOptions: CompareModelOption[],
	config: CompareConfig,
	preferredRef?: string,
): Model<any> | undefined {
	const isExcluded = (model: Model<any>) =>
		model.provider === "xai" ||
		model.provider === "anthropic" ||
		isClaudeCliProviderModel(model) ||
		isSupervisedOnlyModel(config, model);
	if (preferredRef) {
		const [provider, ...modelParts] = preferredRef.split("/");
		const modelId = modelParts.join("/");
		if (provider && modelId) {
			const preferredModel = ctx.modelRegistry.find(provider, modelId);
			if (preferredModel && ctx.modelRegistry.hasConfiguredAuth(preferredModel) && !isClaudeCliProviderModel(preferredModel)) {
				return preferredModel;
			}
		}
	}
	if (ctx.model && ctx.modelRegistry.hasConfiguredAuth(ctx.model) && !isExcluded(ctx.model)) return ctx.model;
	const preferred = compareOptions.map((option) => option.model).filter((model) => !isExcluded(model));
	for (const model of preferred) {
		if (ctx.modelRegistry.hasConfiguredAuth(model)) return model;
	}
	const available = ctx.modelRegistry.getAvailable().filter((model) => !isExcluded(model));
	return available[0];
}

function buildAnalysisPrompt(prompt: string, results: CompareRunResult[]): string {
	return [
		`Prompt: ${prompt}`,
		"",
		...results.map((result) => {
			const body = limitText(result.text || result.errorMessage || "(no output)", 3500);
			return [`Ref: ${result.ref}`, `Label: ${result.label}`, `Response:\n${body}`].join("\n");
		}),
	].join("\n\n");
}

function chooseJudgeModel(
	ctx: ExtensionContext,
	compareOptions: CompareModelOption[],
	config: CompareConfig,
): { model: Model<any> | undefined; decorrelated: boolean } {
	const laneModelRefs = new Set(compareOptions.map((option) => modelRef(option.model)));
	const isExcluded = (model: Model<any>) =>
		model.provider === "xai" ||
		model.provider === "anthropic" ||
		isClaudeCliProviderModel(model) ||
		isSupervisedOnlyModel(config, model);
	if (config.judgeModel) {
		const [provider, ...modelParts] = config.judgeModel.split("/");
		const modelId = modelParts.join("/");
		if (provider && modelId) {
			const pinned = ctx.modelRegistry.find(provider, modelId);
			if (pinned && ctx.modelRegistry.hasConfiguredAuth(pinned) && !isClaudeCliProviderModel(pinned)) {
				return { model: pinned, decorrelated: !laneModelRefs.has(modelRef(pinned)) };
			}
		}
	}
	// Decorrelation rule: prefer any authenticated model that is NOT racing in this run.
	const nonRacing = ctx.modelRegistry
		.getAvailable()
		.filter((model) => !isExcluded(model) && !laneModelRefs.has(modelRef(model)) && ctx.modelRegistry.hasConfiguredAuth(model));
	if (nonRacing.length > 0) {
		// Deterministic pick: lexicographic, so the judge stays stable run-to-run.
		nonRacing.sort((a, b) => modelRef(a).localeCompare(modelRef(b)));
		return { model: nonRacing[0], decorrelated: true };
	}
	return { model: chooseAuxModel(ctx, compareOptions, config), decorrelated: false };
}

function getAnthropicCompareRoute(state: PersistedCompareState): AnthropicCompareRoute {
	return state.anthropicRoute ?? DEFAULT_ANTHROPIC_COMPARE_ROUTE;
}

function anthropicCompareRouteLabel(route: AnthropicCompareRoute): string {
	return route === "cli" ? "cli" : "api";
}

function maybeRouteSelectedOptionsThroughClaudeCli(
	pi: ExtensionAPI,
	ctx: ExtensionContext,
	selectedOptions: CompareModelOption[],
	route: AnthropicCompareRoute,
): CompareModelOption[] {
	if (route !== "cli") return selectedOptions;
	const availability = ensureClaudeCliCompareProvider(pi);
	if (!availability.ok) {
		ctx.ui.notify(
			`Anthropic/Fable compare route is set to Claude Code CLI, but local claude CLI is unavailable${availability.reason ? `: ${availability.reason}` : ""}. Using API/gateway lanes instead.`,
			"warning",
		);
		return selectedOptions;
	}

	let reroutedCount = 0;
	const routed = selectedOptions.map((option) => {
		if (isClaudeCliProviderModel(option.model)) {
			return { ...option, routeNote: option.routeNote ?? getClaudeCliRouteNote() };
		}
		const routedRef = mapAnthropicCompareRefToClaudeCli(option.ref);
		if (!routedRef) return option;
		reroutedCount += 1;
		return {
			...option,
			model: buildClaudeCliCompareModel(),
			description: `${option.description} • local claude -p`,
			routeNote: getClaudeCliRouteNote(),
		};
	});
	if (reroutedCount > 0) {
		ctx.ui.notify(`Routing ${reroutedCount} Anthropic/Fable compare lane(s) through local Claude Code`, "info");
	}
	return routed;
}

function resultBadgeLabels(analysis: CompareAnalysis | undefined, ref: string): string[] {
	if (!analysis) return [];
	const labels: string[] = [];
	if (analysis.recommendedRef === ref) labels.push("recommended");
	if (analysis.actionableRef === ref) labels.push("actionable");
	if (analysis.cautiousRef === ref) labels.push("cautious");
	if (analysis.creativeRef === ref) labels.push("creative");
	if (analysis.outlierRef === ref) labels.push("outlier");
	return labels;
}

function compareEvidenceBadges(run: CompareRunResult): string[] {
	const badges: string[] = [];
	if (run.usedFileEvidence) badges.push("file");
	if (run.usedWebEvidence) badges.push("web");
	return badges;
}

function behaviorObservationForRef(analysis: CompareAnalysis | undefined, ref: string): AgentBehaviorObservation | undefined {
	return analysis?.behaviorObservations?.find((observation) => observation.lane_ref === ref || observation.model_or_agent === baseRefOf(ref) || observation.model_or_agent === ref);
}

function behaviorBadges(observation: AgentBehaviorObservation | undefined): string[] {
	if (!observation) return [];
	return observation.observed_failure_modes.map((mode) => {
		switch (mode.id) {
			case "backend_scope_creep":
				return `backend-creep:${mode.severity}`;
			case "chat_session_language_creep":
				return `chat/session:${mode.severity}`;
			case "generic_visual_convergence":
				return `generic-ui:${mode.severity}`;
			default:
				return `${mode.id}:${mode.severity}`;
		}
	});
}

function behaviorScoreSummary(observation: AgentBehaviorObservation | undefined): string | undefined {
	if (!observation || !isFrontendBehaviorTask(observation.task_type)) return undefined;
	const s = observation.scores;
	return `FE visual:${s.visual_distinctiveness}/5 domain:${s.domain_fit}/5 scope:${s.frontend_scope_discipline}/5 no-backend:${s.avoids_backend_creep}/5 no-chat:${s.avoids_chat_session_language}/5 interact:${s.interaction_quality}/5 a11y:${s.accessibility_and_responsiveness}/5`;
}

class ModelMultiSelectComponent {
	private selected: Set<string>;
	private index = 0;
	private cachedWidth?: number;
	private cachedLines?: string[];
	private scrollOffset = 0;
	private search = "";

	constructor(
		private readonly options: CompareModelOption[],
		initialRefs: string[],
		private readonly prompt: string,
		private readonly onDone: (result: string[] | null) => void,
		private readonly theme: ExtensionContext["ui"]["theme"],
	) {
		this.selected = new Set(initialRefs.filter((ref) => options.some((option) => option.ref === ref)));
		if (this.selected.size === 0 && options[0]) this.selected.add(options[0].ref);
	}

	private getFilteredOptions(): CompareModelOption[] {
		const query = this.search.trim().toLowerCase();
		if (!query) return this.options;
		return this.options.filter((option) => {
			const haystack = `${option.label} ${option.description} ${option.model.provider} ${option.model.id}`.toLowerCase();
			return haystack.includes(query);
		});
	}

	private clampIndex() {
		const filtered = this.getFilteredOptions();
		if (filtered.length === 0) {
			this.index = 0;
			this.scrollOffset = 0;
			return;
		}
		if (this.index >= filtered.length) this.index = filtered.length - 1;
		if (this.index < 0) this.index = 0;
	}

	private updateSearch(next: string) {
		this.search = next;
		this.index = 0;
		this.scrollOffset = 0;
		this.invalidate();
	}

	private ensureScroll(maxVisible: number, filteredLength: number) {
		if (filteredLength <= 0) {
			this.scrollOffset = 0;
			return;
		}
		if (this.index < this.scrollOffset) this.scrollOffset = this.index;
		if (this.index >= this.scrollOffset + maxVisible) this.scrollOffset = this.index - maxVisible + 1;
	}

	private renderList(width: number): string[] {
		const filtered = this.getFilteredOptions();
		const maxVisible = Math.min(12, Math.max(4, filtered.length || 4));
		this.clampIndex();
		this.ensureScroll(maxVisible, filtered.length);
		const visible = filtered.slice(this.scrollOffset, this.scrollOffset + maxVisible);
		const lines: string[] = [];
		if (filtered.length === 0) {
			lines.push(this.theme.fg("warning", "No models match the current search."));
			lines.push(this.theme.fg("dim", "Backspace deletes • Ctrl+U clears search"));
			return lines;
		}
		visible.forEach((option, visibleIndex) => {
			const absoluteIndex = this.scrollOffset + visibleIndex;
			const isSelected = this.selected.has(option.ref);
			const isFocused = absoluteIndex === this.index;
			const marker = isSelected ? this.theme.fg("success", "[x]") : this.theme.fg("dim", "[ ]");
			const pointer = isFocused ? this.theme.fg("accent", "❯") : " ";
			const current = option.isCurrent ? ` ${this.theme.fg("warning", "(current)")}` : "";
			const label = `${pointer} ${marker} ${option.label}${current}`;
			lines.push(truncateToWidth(label, width));
			lines.push(truncateToWidth(`    ${this.theme.fg("muted", option.description)}`, width));
		});
		if (filtered.length > visible.length) {
			lines.push(this.theme.fg("dim", `Showing ${this.scrollOffset + 1}-${this.scrollOffset + visible.length} of ${filtered.length}`));
		}
		return lines;
	}

	render(width: number): string[] {
		if (this.cachedLines && this.cachedWidth === width) return this.cachedLines;
		const innerWidth = Math.max(20, width - 4);
		const lines: string[] = [];
		lines.push(this.theme.fg("accent", this.theme.bold("Multi-model compare")));
		lines.push("");
		lines.push(...wrapTextWithAnsi(`${this.theme.fg("muted", "Prompt:")} ${buildPromptPreview(this.prompt)}`, innerWidth));
		lines.push("");
		lines.push(...wrapTextWithAnsi(this.theme.fg("dim", `Select up to ${MAX_SELECTED_MODELS} models. Type to filter. Space toggles, Enter confirms, Esc cancels.`), innerWidth));
		lines.push(this.theme.fg("dim", `Selected: ${this.selected.size}/${MAX_SELECTED_MODELS}`));
		lines.push(truncateToWidth(`${this.theme.fg("muted", "Search:")} ${this.search || this.theme.fg("dim", "(type to filter)")}`, innerWidth));
		lines.push("");
		lines.push(...this.renderList(innerWidth));
		this.cachedLines = lines.map((line) => truncateToWidth(line, width));
		this.cachedWidth = width;
		return this.cachedLines;
	}

	invalidate(): void {
		this.cachedWidth = undefined;
		this.cachedLines = undefined;
	}

	handleInput(data: string): void {
		const filtered = this.getFilteredOptions();
		if (matchesKey(data, Key.up) && this.index > 0) {
			this.index -= 1;
			this.invalidate();
			return;
		}
		if (matchesKey(data, Key.down) && this.index < filtered.length - 1) {
			this.index += 1;
			this.invalidate();
			return;
		}
		if (matchesKey(data, Key.backspace)) {
			if (this.search.length > 0) this.updateSearch(this.search.slice(0, -1));
			return;
		}
		if (matchesKey(data, Key.ctrl("u"))) {
			if (this.search.length > 0) this.updateSearch("");
			return;
		}
		if (matchesKey(data, Key.space)) {
			const current = filtered[this.index];
			if (!current) return;
			if (this.selected.has(current.ref)) {
				if (this.selected.size > 1) this.selected.delete(current.ref);
			} else if (this.selected.size < MAX_SELECTED_MODELS) {
				this.selected.add(current.ref);
			}
			this.invalidate();
			return;
		}
		if (matchesKey(data, Key.enter)) {
			if (this.selected.size === 0) return;
			this.onDone(Array.from(this.selected));
			return;
		}
		if (matchesKey(data, Key.escape)) {
			this.onDone(null);
			return;
		}
		if (data.length === 1 && data.charCodeAt(0) >= 32 && !matchesKey(data, Key.tab)) {
			this.updateSearch(`${this.search}${data}`);
		}
	}
}

class ScopeSelectorComponent {
	private index = 0;
	private cachedWidth?: number;
	private cachedLines?: string[];
	private readonly options: Array<{ scope: CompareScope; label: string; description: string }> = [
		{ scope: "full", label: "full conversation", description: "best continuity, biggest context" },
		{ scope: "recent5", label: "last 5 turns", description: "good recall with smaller context" },
		{ scope: "recent3", label: "last 3 turns", description: "balanced default for quick compare" },
		{ scope: "recent1", label: "last 1 turn", description: "just the latest exchange" },
		{ scope: "promptOnly", label: "prompt only", description: "ignore prior conversation" },
	];

	constructor(
		currentScope: CompareScope,
		private readonly onDone: (scope: CompareScope | null) => void,
		private readonly theme: ExtensionContext["ui"]["theme"],
	) {
		const idx = this.options.findIndex((option) => option.scope === currentScope);
		this.index = idx === -1 ? 0 : idx;
	}

	render(width: number): string[] {
		if (this.cachedLines && this.cachedWidth === width) return this.cachedLines;
		const lines: string[] = [];
		lines.push(this.theme.fg("accent", this.theme.bold("Compare scope")));
		lines.push(this.theme.fg("dim", "Choose how much conversation history compare should send."));
		lines.push("");
		for (let i = 0; i < this.options.length; i++) {
			const option = this.options[i]!;
			const pointer = i === this.index ? this.theme.fg("accent", "❯") : " ";
			lines.push(truncateToWidth(`${pointer} ${option.label}`, width));
			lines.push(truncateToWidth(`    ${this.theme.fg("muted", option.description)}`, width));
		}
		lines.push("");
		lines.push(this.theme.fg("dim", "Up/Down navigate • Enter select • Esc cancel"));
		this.cachedLines = lines.map((line) => truncateToWidth(line, width));
		this.cachedWidth = width;
		return this.cachedLines;
	}

	invalidate(): void {
		this.cachedWidth = undefined;
		this.cachedLines = undefined;
	}

	handleInput(data: string): void {
		if (matchesKey(data, Key.up) && this.index > 0) {
			this.index -= 1;
			this.invalidate();
			return;
		}
		if (matchesKey(data, Key.down) && this.index < this.options.length - 1) {
			this.index += 1;
			this.invalidate();
			return;
		}
		if (matchesKey(data, Key.enter)) {
			this.onDone(this.options[this.index]?.scope ?? null);
			return;
		}
		if (matchesKey(data, Key.escape)) this.onDone(null);
	}
}

class ComparePresetSelectorComponent {
	private index = 0;
	private cachedWidth?: number;
	private cachedLines?: string[];

	constructor(
		private readonly presets: ComparePresetOption[],
		private readonly onDone: (presetName: string | null) => void,
		private readonly theme: ExtensionContext["ui"]["theme"],
	) {}

	render(width: number): string[] {
		if (this.cachedLines && this.cachedWidth === width) return this.cachedLines;
		const lines: string[] = [];
		lines.push(this.theme.fg("accent", this.theme.bold("Compare preset")));
		lines.push(this.theme.fg("dim", "Choose a preset, then compare the current editor prompt."));
		lines.push("");
		for (let i = 0; i < this.presets.length; i++) {
			const preset = this.presets[i]!;
			const pointer = i === this.index ? this.theme.fg("accent", "❯") : " ";
			lines.push(truncateToWidth(`${pointer} ${preset.name}`, width));
			lines.push(truncateToWidth(`    ${this.theme.fg("muted", preset.description)}`, width));
		}
		lines.push("");
		lines.push(this.theme.fg("dim", "Up/Down navigate • Enter select • Esc cancel"));
		this.cachedLines = lines.map((line) => truncateToWidth(line, width));
		this.cachedWidth = width;
		return this.cachedLines;
	}

	invalidate(): void {
		this.cachedWidth = undefined;
		this.cachedLines = undefined;
	}

	handleInput(data: string): void {
		if (matchesKey(data, Key.up) && this.index > 0) {
			this.index -= 1;
			this.invalidate();
			return;
		}
		if (matchesKey(data, Key.down) && this.index < this.presets.length - 1) {
			this.index += 1;
			this.invalidate();
			return;
		}
		if (matchesKey(data, Key.enter)) {
			this.onDone(this.presets[this.index]?.name ?? null);
			return;
		}
		if (matchesKey(data, Key.escape)) this.onDone(null);
	}
}

class CompareResultsComponent {
	private runs = new Map<string, CompareRunResult>();
	private order: string[];
	private index = 0;
	private done = false;
	private expandedRef?: string;
	private cachedWidth?: number;
	private cachedLines?: string[];
	private globalNote?: string;
	private scrollOffset = 0;
	private layout: CompareLayout = "stacked";
	private analysis?: CompareAnalysis;
	private analysisStatus: "idle" | "running" | "done" | "error" = "idle";
	private analysisNote?: string;
	public switchWinnerModel = false;

	constructor(
		private readonly prompt: string,
		private readonly requestedScope: CompareScope,
		options: CompareModelOption[],
		private readonly theme: ExtensionContext["ui"]["theme"],
		private readonly mode: { calibration: boolean },
		private readonly onDone: (action: CompareAction) => void,
		private readonly onAbort: () => void,
		private readonly onAbortRun: (ref: string) => void,
	) {
		this.order = options.map((option) => option.ref);
		for (const option of options) {
			this.runs.set(option.ref, {
				ref: option.ref,
				provider: option.model.provider,
				modelId: option.model.id,
				label: option.label,
				text: "",
				status: "pending",
				servedByRef: option.ref,
			});
		}
	}

	getAnalysis(): CompareAnalysis | undefined {
		return this.analysis;
	}

	setGlobalNote(note: string | undefined) {
		this.globalNote = note;
		this.invalidate();
	}

	setAnalysisRunning(note?: string) {
		this.analysisStatus = "running";
		this.analysisNote = note;
		this.invalidate();
	}

	setAnalysis(analysis: CompareAnalysis | undefined) {
		this.analysis = analysis;
		this.analysisStatus = analysis ? "done" : "idle";
		this.analysisNote = undefined;
		// Calibration mode: never reveal or pre-focus the judge's pick before the human chooses.
		if (analysis?.recommendedRef && !this.mode.calibration) {
			const idx = this.order.indexOf(analysis.recommendedRef);
			if (idx >= 0) this.index = idx;
		}
		this.invalidate();
	}

	setAnalysisError(note: string) {
		this.analysisStatus = "error";
		this.analysisNote = note;
		this.invalidate();
	}

	updateRun(ref: string, patch: Partial<CompareRunResult>) {
		const current = this.runs.get(ref);
		if (!current) return;
		this.runs.set(ref, { ...current, ...patch });
		this.invalidate();
	}

	markComplete() {
		this.done = true;
		this.invalidate();
	}

	private getSelected(): CompareRunResult | undefined {
		const ref = this.order[this.index];
		return ref ? this.runs.get(ref) : undefined;
	}

	private renderAnalysis(width: number): string[] {
		const lines: string[] = [];
		const innerWidth = Math.max(20, width - 2);
		lines.push(this.theme.fg("accent", this.theme.bold(`Scope: ${scopeLabel(this.requestedScope)}`)));
		if (this.analysisStatus === "running") {
			lines.push(...wrapTextWithAnsi(this.theme.fg("dim", this.analysisNote ?? "Analyzing consensus and ranking responses…"), innerWidth));
			return lines;
		}
		if (this.analysisStatus === "error") {
			lines.push(...wrapTextWithAnsi(this.theme.fg("warning", this.analysisNote ?? "Analysis unavailable"), innerWidth));
			return lines;
		}
		if (!this.analysis) return lines;
		const judgeMeta = [
			this.analysis.judgeRef ? `judge: ${this.analysis.judgeRef}${this.analysis.judgeDecorrelated === false ? " (correlated!)" : ""}` : undefined,
			this.analysis.taskShape ? `shape: ${this.analysis.taskShape}` : undefined,
		]
			.filter(Boolean)
			.join(" • ");
		if (judgeMeta) lines.push(...wrapTextWithAnsi(this.theme.fg("dim", judgeMeta), innerWidth));
		if (this.analysis.rubric) {
			if (this.analysis.rubric.must.length > 0) {
				lines.push(...wrapTextWithAnsi(`${this.theme.fg("success", "Rubric must:")} ${this.analysis.rubric.must.join(" · ")}`, innerWidth));
			}
			if (this.analysis.rubric.mustNot.length > 0) {
				lines.push(...wrapTextWithAnsi(`${this.theme.fg("warning", "Must not:")} ${this.analysis.rubric.mustNot.join(" · ")}`, innerWidth));
			}
			if (this.analysis.rubric.premiseCheck) {
				lines.push(...wrapTextWithAnsi(this.theme.fg("dim", `Premise: ${this.analysis.rubric.premiseCheck}`), innerWidth));
			}
		}
		if (this.mode.calibration) {
			lines.push(...wrapTextWithAnsi(this.theme.fg("accent", "calibration: judge verdict hidden until you pick ([r] disabled)"), innerWidth));
		} else {
			const badges: string[] = [];
			if (this.analysis.recommendedRef) badges.push(`recommended: ${this.analysis.recommendedRef}`);
			if (this.analysis.actionableRef) badges.push(`actionable: ${this.analysis.actionableRef}`);
			if (this.analysis.cautiousRef) badges.push(`cautious: ${this.analysis.cautiousRef}`);
			if (this.analysis.creativeRef) badges.push(`creative: ${this.analysis.creativeRef}`);
			if (this.analysis.outlierRef) badges.push(`outlier: ${this.analysis.outlierRef}`);
			if (badges.length > 0) lines.push(...wrapTextWithAnsi(this.theme.fg("dim", badges.join(" • ")), innerWidth));
			if (this.analysis.scores?.length) {
				const scoreLine = this.analysis.scores.map((entry) => `${entry.ref} ${entry.score}/10`).join(" • ");
				lines.push(...wrapTextWithAnsi(this.theme.fg("dim", `scores: ${scoreLine}`), innerWidth));
			}
			const behaviorLines = (this.analysis.behaviorObservations ?? [])
				.filter((observation) => isFrontendBehaviorTask(observation.task_type))
				.slice(0, 4)
				.map((observation) => `${observation.model_or_agent} v${observation.scores.visual_distinctiveness} d${observation.scores.domain_fit} scope${observation.scores.frontend_scope_discipline} noBE${observation.scores.avoids_backend_creep} noChat${observation.scores.avoids_chat_session_language}`);
			if (behaviorLines.length > 0) {
				lines.push(...wrapTextWithAnsi(this.theme.fg("dim", `FE behavior: ${behaviorLines.join(" • ")}`), innerWidth));
			}
		}
		if (this.analysis.consensus.length > 0) {
			lines.push(this.theme.fg("success", "Consensus"));
			for (const item of this.analysis.consensus) lines.push(...wrapTextWithAnsi(`- ${item}`, innerWidth));
		}
		if (this.analysis.disagreements.length > 0) {
			lines.push(this.theme.fg("warning", "Disagreements"));
			for (const item of this.analysis.disagreements) lines.push(...wrapTextWithAnsi(`- ${item}`, innerWidth));
		}
		if (this.analysis.contradictions?.length) {
			lines.push(this.theme.fg("error", "Contradictions (resolve by evidence, never average)"));
			for (const item of this.analysis.contradictions) lines.push(...wrapTextWithAnsi(`- ${item}`, innerWidth));
		}
		if (this.analysis.recommendationReason && !this.mode.calibration) {
			lines.push(...wrapTextWithAnsi(this.theme.fg("dim", `Why: ${this.analysis.recommendationReason}`), innerWidth));
		}
		return lines;
	}

	private renderRunCard(run: CompareRunResult, width: number, selected: boolean): string[] {
		const lines: string[] = [];
		const now = Date.now();
		const statusColor =
			run.status === "done"
				? "success"
				: run.status === "error"
					? "error"
					: run.status === "aborted"
						? "warning"
						: "accent";
		const statusIcon =
			run.status === "done" ? "✓" : run.status === "error" ? "✗" : run.status === "aborted" ? "◐" : "⏳";
		const pointer = selected ? this.theme.fg("accent", "❯ ") : "  ";
		const usage = formatUsage(run.usage);
		const duration = formatDuration(run.durationMs);
		const timingMeta = buildRunTimingParts(run, now).join(" • ");
		const meta = [usage, duration, timingMeta].filter(Boolean).join(" • ");
		const rankingBadges = this.mode.calibration ? [] : resultBadgeLabels(this.analysis, run.ref);
		const scoreEntry = this.mode.calibration ? undefined : this.analysis?.scores?.find((entry) => entry.ref === run.ref);
		if (scoreEntry) rankingBadges.unshift(`${scoreEntry.score}/10`);
		const evidenceBadges = compareEvidenceBadges(run);
		const behaviorObservation = behaviorObservationForRef(this.analysis, run.ref);
		const badges = [...rankingBadges, ...evidenceBadges, ...behaviorBadges(behaviorObservation)];
		const badgeText = badges.length > 0 ? ` ${this.theme.fg("warning", `[${badges.join(", ")}]`)}` : "";
		const headerBase = `${pointer}${this.theme.fg(statusColor as any, statusIcon)} ${this.theme.fg("accent", run.label)}${badgeText}`;
		const header = meta ? `${headerBase} ${this.theme.fg("dim", `(${meta})`)}` : headerBase;
		lines.push(truncateToWidth(header, width));
		if (run.note) lines.push(truncateToWidth(`    ${this.theme.fg("dim", run.note)}`, width));
		const behaviorSummary = behaviorScoreSummary(behaviorObservation);
		if (behaviorSummary) lines.push(truncateToWidth(`    ${this.theme.fg("dim", behaviorSummary)}`, width));
		if (run.usedToolNames && run.usedToolNames.length > 0) {
			lines.push(
				truncateToWidth(
					`    ${this.theme.fg("muted", `tools: ${run.usedToolNames.join(", ")}`)}`,
					width,
				),
			);
		}
		if (run.recentToolActivity && run.recentToolActivity.length > 0 && this.expandedRef === run.ref) {
			lines.push(
				truncateToWidth(
					`    ${this.theme.fg("dim", `activity: ${run.recentToolActivity.join(" • ")}`)}`,
					width,
				),
			);
		}
		if (hasSlowStart(run, now)) {
			lines.push(truncateToWidth(`    ${this.theme.fg("warning", "slow start: request sent, still waiting for first token")}`, width));
		}
		const rawBody = run.errorMessage ? `${this.theme.fg("error", run.errorMessage)}` : run.text || this.theme.fg("dim", "(waiting…)");
		const previewWidth = Math.max(20, width - 4);
		const wrapped = wrapTextWithAnsi(rawBody, previewWidth);
		const maxLines = this.expandedRef === run.ref ? 12 : selected ? 6 : 3;
		const bodyLines = wrapped.slice(Math.max(0, wrapped.length - maxLines));
		for (const line of bodyLines) lines.push(truncateToWidth(`    ${line}`, width));
		if (wrapped.length > bodyLines.length) lines.push(truncateToWidth(`    ${this.theme.fg("dim", "…more (Enter toggles)")}`, width));
		return lines;
	}

	private ensureScroll(maxVisible: number) {
		if (this.index < this.scrollOffset) this.scrollOffset = this.index;
		if (this.index >= this.scrollOffset + maxVisible) this.scrollOffset = this.index - maxVisible + 1;
	}

	private renderColumns(width: number): string[] | null {
		const cardCount = this.order.length;
		if (cardCount === 0) return [];
		const gap = 2;
		const innerWidth = Math.max(24, width - 2);
		const cardWidth = Math.floor((innerWidth - gap * (cardCount - 1)) / cardCount);
		if (cardWidth < 28) return null;
		const cards = this.order.map((ref) => this.renderRunCard(this.runs.get(ref)!, cardWidth, this.getSelected()?.ref === ref));
		const maxLines = Math.max(...cards.map((card) => card.length));
		const rows: string[] = [];
		for (let i = 0; i < maxLines; i++) {
			rows.push(truncateToWidth(cards.map((card) => padAnsiRight(card[i] ?? "", cardWidth)).join(" ".repeat(gap)), width));
		}
		return rows;
	}

	render(width: number): string[] {
		if (this.cachedLines && this.cachedWidth === width) return this.cachedLines;
		const innerWidth = Math.max(24, width - 2);
		const lines: string[] = [];
		lines.push(this.theme.fg("accent", this.theme.bold("Compare results")));
		lines.push(...wrapTextWithAnsi(`${this.theme.fg("muted", "Prompt:")} ${buildPromptPreview(this.prompt)}`, innerWidth));
		lines.push("");
		if (!this.done) {
			lines.push(
				...wrapTextWithAnsi(
					this.theme.fg(
						"dim",
						`Running… [x] stops the selected lane. Esc closes and saves finished/partial results. ${this.layout === "columns" ? "Left/Right" : "Up/Down"} changes focus. Enter expands. [v] layout:${this.layout}.`,
					),
					innerWidth,
				),
			);
		} else {
			const recommendedHint = this.mode.calibration ? "" : " • [r] recommended";
			lines.push(
				...wrapTextWithAnsi(
					this.theme.fg(
						"dim",
						`Done. Esc displays results in the conversation • [n] discard • Up/Down selects • Enter expands • [w] pick winner • [c] continue from winner${recommendedHint} • [v] layout:${this.layout}`,
					),
					innerWidth,
				),
			);
		}
		if (this.globalNote) lines.push(...wrapTextWithAnsi(this.theme.fg("warning", this.globalNote), innerWidth));
		lines.push("");
		lines.push(...this.renderAnalysis(innerWidth));
		lines.push("");
		if (this.layout === "columns") {
			const columnLines = this.renderColumns(width);
			if (columnLines) {
				lines.push(...columnLines);
			} else {
				lines.push(...wrapTextWithAnsi(this.theme.fg("dim", "Terminal too narrow for columns; using stacked view."), innerWidth));
				lines.push("");
				this.layout = "stacked";
			}
		}
		if (this.layout === "stacked") {
			const maxVisible = Math.min(this.order.length, 8);
			this.ensureScroll(Math.max(1, maxVisible));
			const visibleRefs = this.order.slice(this.scrollOffset, this.scrollOffset + Math.max(1, maxVisible));
			for (const ref of visibleRefs) {
				const run = this.runs.get(ref);
				if (!run) continue;
				lines.push(...this.renderRunCard(run, innerWidth, this.getSelected()?.ref === ref));
				lines.push("");
			}
			if (this.order.length > visibleRefs.length) lines.push(this.theme.fg("dim", `Showing ${this.scrollOffset + 1}-${this.scrollOffset + visibleRefs.length} of ${this.order.length}`));
		}
		this.cachedLines = lines.map((line) => truncateToWidth(line, width));
		this.cachedWidth = width;
		return this.cachedLines;
	}

	invalidate(): void {
		this.cachedWidth = undefined;
		this.cachedLines = undefined;
	}

	handleInput(data: string): void {
		if ((matchesKey(data, Key.up) || matchesKey(data, Key.left)) && this.index > 0) {
			this.index -= 1;
			this.invalidate();
			return;
		}
		if ((matchesKey(data, Key.down) || matchesKey(data, Key.right)) && this.index < this.order.length - 1) {
			this.index += 1;
			this.invalidate();
			return;
		}
		if (matchesKey(data, "v")) {
			this.layout = this.layout === "stacked" ? "columns" : "stacked";
			this.invalidate();
			return;
		}
		if (matchesKey(data, Key.enter)) {
			const selected = this.getSelected();
			if (!selected) return;
			this.expandedRef = this.expandedRef === selected.ref ? undefined : selected.ref;
			this.invalidate();
			return;
		}
		if (!this.done) {
			if (matchesKey(data, "x")) {
				const selected = this.getSelected();
				if (selected && (selected.status === "pending" || selected.status === "running")) {
					this.onAbortRun(selected.ref);
				}
				return;
			}
			if (matchesKey(data, Key.escape)) this.onAbort();
			return;
		}
		if (matchesKey(data, Key.escape)) {
			this.onDone({ type: "append-all" });
			return;
		}
		if (matchesKey(data, "n")) {
			this.onDone(null);
			return;
		}
		if (matchesKey(data, "r") && this.analysis?.recommendedRef && !this.mode.calibration) {
			const idx = this.order.indexOf(this.analysis.recommendedRef);
			if (idx >= 0) {
				this.index = idx;
				this.invalidate();
			}
			return;
		}
		if (matchesKey(data, "w")) {
			const selected = this.getSelected();
			if (!selected) return;
			this.onDone({ type: "pick-winner", ref: selected.ref, switchModel: false });
			return;
		}
		if (matchesKey(data, "c")) {
			const selected = this.getSelected();
			if (!selected) return;
			this.onDone({ type: "continue-winner", ref: selected.ref, switchModel: false });
		}
	}
}

async function showModelSelector(ctx: ExtensionContext, prompt: string, options: CompareModelOption[], initialRefs: string[]) {
	return ctx.ui.custom<string[] | null>((tui, theme, _kb, done) => {
		const selector = new ModelMultiSelectComponent(options, initialRefs, prompt, done, theme);
		return {
			render(width: number) {
				return selector.render(width);
			},
			invalidate() {
				selector.invalidate();
			},
			handleInput(data: string) {
				selector.handleInput(data);
				tui.requestRender();
			},
		};
	});
}

async function showScopeSelector(ctx: ExtensionContext, currentScope: CompareScope) {
	return ctx.ui.custom<CompareScope | null>((tui, theme, _kb, done) => {
		const selector = new ScopeSelectorComponent(currentScope, done, theme);
		return {
			render(width: number) {
				return selector.render(width);
			},
			invalidate() {
				selector.invalidate();
			},
			handleInput(data: string) {
				selector.handleInput(data);
				tui.requestRender();
			},
		};
	});
}

async function showPresetSelector(ctx: ExtensionContext, config: CompareConfig) {
	const presets = buildPresetOptions(config);
	if (presets.length === 0) return null;
	return ctx.ui.custom<string | null>((tui, theme, _kb, done) => {
		const selector = new ComparePresetSelectorComponent(presets, done, theme);
		return {
			render(width: number) {
				return selector.render(width);
			},
			invalidate() {
				selector.invalidate();
			},
			handleInput(data: string) {
				selector.handleInput(data);
				tui.requestRender();
			},
		};
	});
}

async function analyzeCompareResults(ctx: ExtensionContext, prompt: string, results: CompareRunResult[], compareOptions: CompareModelOption[], config: CompareConfig, analysisSignal?: AbortSignal): Promise<CompareAnalysis | null> {
	const successful = results.filter((result) => result.status === "done" && result.text.trim());
	if (successful.length < 2) return null;
	const judge = chooseJudgeModel(ctx, compareOptions, config);
	if (!judge.model) return null;
	const auth = await ctx.modelRegistry.getApiKeyAndHeaders(judge.model);
	if (!auth.ok) return null;
	const response = await completeSimple(
		judge.model,
		{
			systemPrompt: ANALYSIS_SYSTEM_PROMPT,
			messages: [
				{
					role: "user",
					content: [{ type: "text", text: buildAnalysisPrompt(prompt, successful) }],
					timestamp: Date.now(),
				},
			],
		},
		{
			apiKey: auth.apiKey,
			headers: auth.headers,
			signal: analysisSignal,
			maxRetries: 0,
		},
	);
	if (response.stopReason === "aborted") return null;
	const analysis = parseAnalysisJson(extractText(response), new Set(successful.map((result) => result.ref)));
	if (!analysis) return null;
	analysis.judgeRef = modelRef(judge.model);
	analysis.judgeDecorrelated = judge.decorrelated;
	return analysis;
}

interface CompareRunOptions {
	runId: string;
	phase: "single";
	calibration: boolean;
	autoCloseout: CompareAutoCloseoutMode;
	timeoutMs: number | null;
}

async function runComparePrompt(
	pi: ExtensionAPI,
	ctx: ExtensionContext,
	prompt: string,
	selectedOptions: CompareModelOption[],
	state: PersistedCompareState,
	requestedScope: CompareScope,
	config: CompareConfig,
	runOptions: CompareRunOptions,
): Promise<CompareFlowResult | null> {
	const settings = SettingsManager.create(ctx.cwd, getAgentDir());
	const currentThinking = getCurrentThinkingLevel(pi);
	const reasoning = currentThinking === "off" ? undefined : currentThinking;
	const transport = settings.getTransport();
	const thinkingBudgets = settings.getThinkingBudgets();
	const priorityFastMode = compareFastModeEnabled(ctx.cwd);
	const compareRunId = runOptions.runId;

	appendCompareTrace({
		type: "compare-run-start",
		runId: compareRunId,
		timestamp: Date.now(),
		cwd: ctx.cwd,
		sessionId: ctx.sessionManager.getSessionId(),
		requestedScope,
		phase: runOptions.phase,
		autoCloseout: runOptions.autoCloseout,
		timeoutMs: runOptions.timeoutMs,
		reasoning: reasoning ?? "off",
		priorityFastMode,
		selectedRefs: selectedOptions.map((option) => option.ref),
		selectedLaneModels: selectedOptions.map((option) => modelRef(option.model)),
		promptPreview: buildPromptPreview(prompt),
	});

	return ctx.ui.custom<CompareFlowResult | null>((tui, theme, _kb, done) => {
		let latestAnalysis: CompareAnalysis | undefined;
		let component: CompareResultsComponent;
		let finished = false;
		let timeoutTriggered = false;
		let autoTimeoutTimer: ReturnType<typeof setTimeout> | undefined;
		const stopAutoTimeout = () => {
			if (!autoTimeoutTimer) return;
			clearTimeout(autoTimeoutTimer);
			autoTimeoutTimer = undefined;
		};
		const finish = (value: CompareFlowResult | null) => {
			if (finished) return;
			finished = true;
			stopAutoTimeout();
			done(value);
		};
		const abortController = new AbortController();
		const laneControllers = new Map<string, AbortController>();
		const manuallyAbortedRefs = new Set<string>();
		const results = new Map<string, CompareRunResult>();
		for (const option of selectedOptions) {
			results.set(option.ref, {
				ref: option.ref,
				provider: option.model.provider,
				modelId: option.model.id,
				label: option.label,
				text: "",
				status: "pending",
				servedByRef: option.ref,
				note: option.routeNote,
			});
		}
		const renderTicker = setInterval(() => {
			tui.requestRender();
		}, 500);
		const stopRenderTicker = () => clearInterval(renderTicker);
		const markLaneAborted = (ref: string, reason: string): CompareRunResult | undefined => {
			const current = results.get(ref);
			if (!current || isTerminalCompareStatus(current.status)) return current;
			const now = Date.now();
			const next: CompareRunResult = {
				...current,
				status: "aborted",
				errorMessage: current.errorMessage ?? reason,
				durationMs: current.requestedAt ? now - current.requestedAt : current.durationMs,
				completedAt: now,
				note: [current.note, reason].filter(Boolean).join(" • "),
			};
			results.set(ref, next);
			component?.updateRun(ref, next);
			tui.requestRender();
			return next;
		};
		const abortLane = (ref: string, reason = "selected lane aborted") => {
			manuallyAbortedRefs.add(ref);
			laneControllers.get(ref)?.abort();
			markLaneAborted(ref, reason);
		};
		const collectPreservedResults = (): CompareRunResult[] =>
			selectedOptions
				.map((option) => results.get(option.ref))
				.filter((result): result is CompareRunResult => Boolean(result))
				.filter((result) => result.status === "done" || result.status === "aborted" || Boolean(result.errorMessage) || Boolean(result.text.trim()))
				.map((result) => {
					if (result.status === "pending" || result.status === "running") {
						return {
							...result,
							status: "aborted" as const,
							errorMessage: result.errorMessage ?? "Canceled before completion",
							note: [result.note, "partial before cancel"].filter(Boolean).join(" • "),
						};
					}
					return result;
				});

		component = new CompareResultsComponent(prompt, requestedScope, selectedOptions, theme, { calibration: runOptions.calibration }, (action) => {
			abortController.abort();
			for (const controller of laneControllers.values()) controller.abort();
			stopRenderTicker();
			finish({
				action,
				results: selectedOptions.map((option) => results.get(option.ref)!).filter(Boolean),
				analysis: latestAnalysis,
				requestedScope,
			});
		}, () => {
			abortController.abort();
			for (const controller of laneControllers.values()) controller.abort();
			stopRenderTicker();
			const preservedResults = collectPreservedResults();
			if (preservedResults.length > 0) {
				finish({
					action: { type: "cancel-keep" },
					results: preservedResults,
					analysis: latestAnalysis,
					requestedScope,
				});
				return;
			}
			finish(null);
		}, abortLane);
		component.switchWinnerModel = Boolean(state.switchWinnerModel);
		if (runOptions.timeoutMs && runOptions.timeoutMs > 0) {
			autoTimeoutTimer = setTimeout(() => {
				if (finished) return;
				timeoutTriggered = true;
				const reason = `auto timeout after ${formatDurationHuman(runOptions.timeoutMs!)}; pruning unfinished lane and closing out with completed results`;
				component.setGlobalNote(`Auto timeout reached after ${formatDurationHuman(runOptions.timeoutMs!)} — pruning unfinished lanes and closing out with successful results.`);
				appendCompareTrace({
					type: "compare-auto-timeout",
					runId: compareRunId,
					timestamp: Date.now(),
					timeoutMs: runOptions.timeoutMs,
					unfinishedRefs: selectedOptions
						.map((option) => results.get(option.ref))
						.filter((result): result is CompareRunResult => Boolean(result) && (result.status === "pending" || result.status === "running"))
						.map((result) => result.ref),
					promptPreview: buildPromptPreview(prompt),
				});
				for (const option of selectedOptions) {
					const result = results.get(option.ref);
					if (result?.status === "pending" || result?.status === "running") abortLane(option.ref, reason);
				}
			}, runOptions.timeoutMs);
			(autoTimeoutTimer as { unref?: () => void }).unref?.();
		}
		const updateRunState = (ref: string, patch: Partial<CompareRunResult>) => {
			const current = results.get(ref);
			if (!current) return;
			if (isTerminalCompareStatus(current.status) && patch.status !== current.status) return;
			const next = { ...current, ...patch };
			results.set(ref, next);
			component.updateRun(ref, next);
		};

		const runOneAttempt = async (baseOption: CompareModelOption, attemptModel: Model<any>, isFallback: boolean, laneSignal: AbortSignal): Promise<CompareRunResult> => {
			const attemptRef = modelRef(attemptModel);
			const startedAt = Date.now();
			const lanePrompt = baseOption.lanePrompt ?? prompt;
			const context = buildCompareContextForModel(ctx, lanePrompt, requestedScope, attemptModel);
			const current = results.get(baseOption.ref)!;
			let requestSentAt: number | undefined;
			let firstEventAt: number | undefined;
			let firstTokenAt: number | undefined;
			const buildAttemptNote = (phase?: string) =>
				[
					baseOption.routeNote,
					phase,
					context.scopeUsed !== requestedScope ? `fit:${scopeLabel(context.scopeUsed)}` : undefined,
					isFallback ? `fallback:${attemptRef}` : undefined,
				]
					.filter(Boolean)
					.join(" • ");
			updateRunState(baseOption.ref, {
				status: "running",
				servedByRef: attemptRef,
				note: buildAttemptNote("authorizing"),
				requestedAt: startedAt,
			});
			tui.requestRender();

			const auth = isClaudeCliProviderModel(attemptModel)
				? { ok: true, apiKey: "", headers: {} as Record<string, string> }
				: await ctx.modelRegistry.getApiKeyAndHeaders(attemptModel);
			const authReadyAt = Date.now();
			if (!auth.ok) {
				return {
					...current,
					status: "error",
					errorMessage: auth.error,
					durationMs: Date.now() - startedAt,
					servedByRef: attemptRef,
					scopeUsed: context.scopeUsed,
					note: buildAttemptNote("auth failed"),
					requestedAt: startedAt,
					authReadyAt,
					completedAt: Date.now(),
				};
			}

			updateRunState(baseOption.ref, {
				status: "running",
				servedByRef: attemptRef,
				note: buildAttemptNote("connecting"),
				scopeUsed: context.scopeUsed,
				requestedAt: startedAt,
				authReadyAt,
			});
			tui.requestRender();

			let text = "";
			let thinking = "";
			try {
				if (isClaudeCliProviderModel(attemptModel)) {
					if (!requestSentAt) {
						requestSentAt = Date.now();
						updateRunState(baseOption.ref, {
							status: "running",
							servedByRef: attemptRef,
							note: buildAttemptNote("request-sent"),
							scopeUsed: context.scopeUsed,
							requestedAt: startedAt,
							authReadyAt,
							requestSentAt,
						});
						tui.requestRender();
					}
					const compareStream = streamClaudeCliCompare(attemptModel as any, context, {
						signal: laneSignal,
						transport,
						reasoning,
						thinkingBudgets,
						maxRetries: 0,
					});
					for await (const event of compareStream) {
						if (!firstEventAt && event.type !== "start") firstEventAt = Date.now();
						if (event.type === "text_delta") {
							text += event.delta;
							if (!firstTokenAt) firstTokenAt = Date.now();
							updateRunState(baseOption.ref, {
								text,
								thinking,
								status: "running",
								servedByRef: attemptRef,
								scopeUsed: context.scopeUsed,
								note: buildAttemptNote("streaming"),
								requestedAt: startedAt,
								authReadyAt,
								requestSentAt,
								firstEventAt,
								firstTokenAt,
							});
							tui.requestRender();
							continue;
						}
						if (event.type === "thinking_delta") {
							thinking += event.delta;
							updateRunState(baseOption.ref, {
								text,
								thinking,
								status: "running",
								servedByRef: attemptRef,
								scopeUsed: context.scopeUsed,
								note: buildAttemptNote(text ? "streaming" : "thinking"),
								requestedAt: startedAt,
								authReadyAt,
								requestSentAt,
								firstEventAt,
								firstTokenAt,
							});
							tui.requestRender();
							continue;
						}
						if (event.type === "done") {
							return {
								...current,
								text: extractText(event.message) || text,
								thinking,
								status: "done",
								stopReason: event.message.stopReason,
								usage: event.message.usage,
								durationMs: Date.now() - startedAt,
								servedByRef: attemptRef,
								scopeUsed: context.scopeUsed,
								note: buildAttemptNote(),
								requestedAt: startedAt,
								authReadyAt,
								requestSentAt,
								firstEventAt,
								firstTokenAt,
								completedAt: Date.now(),
							};
						}
						if (event.type === "error") {
							return {
								...current,
								text: extractText(event.error) || text,
								thinking,
								status: event.reason === "aborted" ? "aborted" : "error",
								stopReason: event.error.stopReason,
								errorMessage: event.error.errorMessage,
								usage: event.error.usage,
								durationMs: Date.now() - startedAt,
								servedByRef: attemptRef,
								scopeUsed: context.scopeUsed,
								note: buildAttemptNote(),
								requestedAt: startedAt,
								authReadyAt,
								requestSentAt,
								firstEventAt,
								firstTokenAt,
								completedAt: Date.now(),
							};
						}
					}
					return {
						...current,
						text,
						thinking,
						status: laneSignal.aborted ? "aborted" : "error",
						errorMessage: laneSignal.aborted ? "Aborted" : "Unknown compare stream failure",
						durationMs: Date.now() - startedAt,
						servedByRef: attemptRef,
						scopeUsed: context.scopeUsed,
						note: buildAttemptNote(),
						requestedAt: startedAt,
						authReadyAt,
						requestSentAt,
						firstEventAt,
						firstTokenAt,
						completedAt: Date.now(),
					};
				}

				const helperResult = await runCompareLaneWithHelperSession({
					ctx,
					model: attemptModel,
					prompt: lanePrompt,
					baseMessages: context.agentMessages,
					signal: laneSignal,
					onUpdate: (update) => {
						if (update.requestSentAt) requestSentAt = update.requestSentAt;
						if (update.firstEventAt) firstEventAt = update.firstEventAt;
						if (update.firstTokenAt) firstTokenAt = update.firstTokenAt;
						if (typeof update.text === "string") text = update.text;
						if (typeof update.thinking === "string") thinking = update.thinking;
						updateRunState(baseOption.ref, {
							text,
							thinking,
							status: "running",
							servedByRef: attemptRef,
							scopeUsed: context.scopeUsed,
							note: buildAttemptNote(update.note ?? (text ? "streaming" : "thinking")),
							requestedAt: startedAt,
							authReadyAt,
							requestSentAt,
							firstEventAt,
							firstTokenAt,
						});
						if (update.note || update.text || update.thinking || update.firstEventAt || update.firstTokenAt) {
							tui.requestRender();
						}
					},
				});

				return {
					...current,
					text: helperResult.text || text,
					thinking: helperResult.thinking || thinking,
					status: helperResult.status,
					stopReason: helperResult.stopReason,
					errorMessage: helperResult.errorMessage,
					usage: helperResult.usage,
					durationMs: Date.now() - startedAt,
					servedByRef: attemptRef,
					scopeUsed: context.scopeUsed,
					note: buildAttemptNote(helperResult.preflightWarnings.join(" • ") || undefined),
					requestedAt: startedAt,
					authReadyAt,
					requestSentAt,
					firstEventAt,
					firstTokenAt,
					completedAt: Date.now(),
					usedToolNames: helperResult.usedToolNames,
					usedFileEvidence: helperResult.usedFileEvidence,
					usedWebEvidence: helperResult.usedWebEvidence,
					recentToolActivity: helperResult.recentToolActivity,
				};
			} catch (error) {
				return {
					...current,
					text,
					thinking,
					status: laneSignal.aborted ? "aborted" : "error",
					errorMessage: error instanceof Error ? error.message : String(error),
					durationMs: Date.now() - startedAt,
					servedByRef: attemptRef,
					scopeUsed: context.scopeUsed,
					note: buildAttemptNote(),
					requestedAt: startedAt,
					authReadyAt,
					requestSentAt,
					firstEventAt,
					firstTokenAt,
					completedAt: Date.now(),
				};
			}
		};

		const runOneAttemptWithManualAbort = async (
			option: CompareModelOption,
			attemptModel: Model<any>,
			isFallback: boolean,
			laneController: AbortController,
		): Promise<CompareRunResult> => {
			if (manuallyAbortedRefs.has(option.ref) || laneController.signal.aborted) {
				return markLaneAborted(option.ref, "selected lane aborted before request") ?? results.get(option.ref)!;
			}

			let abortHandler: (() => void) | undefined;
			const attemptPromise = runOneAttempt(option, attemptModel, isFallback, laneController.signal).catch((error) => {
				const current = results.get(option.ref)!;
				const now = Date.now();
				return {
					...current,
					status: laneController.signal.aborted ? "aborted" as const : "error" as const,
					errorMessage: error instanceof Error ? error.message : String(error),
					durationMs: current.requestedAt ? now - current.requestedAt : current.durationMs,
					completedAt: now,
				};
			});
			const abortPromise = new Promise<CompareRunResult>((resolve) => {
				abortHandler = () => {
					const reason = manuallyAbortedRefs.has(option.ref) ? "selected lane aborted" : "compare run aborted";
					resolve(markLaneAborted(option.ref, reason) ?? results.get(option.ref)!);
				};
				if (laneController.signal.aborted) abortHandler();
				else laneController.signal.addEventListener("abort", abortHandler, { once: true });
			});
			try {
				return await Promise.race([attemptPromise, abortPromise]);
			} finally {
				if (abortHandler) laneController.signal.removeEventListener("abort", abortHandler);
			}
		};

		const startRuns = async () => {
			await Promise.allSettled(
				selectedOptions.map(async (option) => {
					const laneController = createChildAbortController(abortController.signal);
					laneControllers.set(option.ref, laneController);
					let finalResult = results.get(option.ref)!;
					try {
						const fallbackRefs = getFallbackModelRefs(option.ref);
						const fallbackModels = fallbackRefs
							.map((fallbackRef) => {
								const [provider, modelId] = fallbackRef.split("/", 2);
								return provider && modelId ? ctx.modelRegistry.find(provider, modelId) : undefined;
							})
							.filter((model): model is Model<any> => Boolean(model));
						const attemptModels: Model<any>[] = [option.model, ...fallbackModels];
						for (let i = 0; i < attemptModels.length; i++) {
							const attemptModel = attemptModels[i]!;
							if (manuallyAbortedRefs.has(option.ref) || laneController.signal.aborted) {
								finalResult = markLaneAborted(option.ref, manuallyAbortedRefs.has(option.ref) ? "selected lane aborted" : "compare run aborted") ?? finalResult;
								break;
							}
							const attemptResult = await runOneAttemptWithManualAbort(option, attemptModel, i > 0, laneController);
							results.set(option.ref, attemptResult);
							updateRunState(option.ref, attemptResult);
							tui.requestRender();
							finalResult = attemptResult;
							if (attemptResult.status === "done" || attemptResult.status === "aborted") break;
							if (i < attemptModels.length - 1 && shouldTryFallback(attemptResult.errorMessage)) continue;
							break;
						}
					} catch (error) {
						const current = results.get(option.ref)!;
						const now = Date.now();
						finalResult = {
							...current,
							status: laneController.signal.aborted ? "aborted" : "error",
							errorMessage: error instanceof Error ? error.message : String(error),
							durationMs: current.requestedAt ? now - current.requestedAt : current.durationMs,
							completedAt: now,
						};
					}
					results.set(option.ref, finalResult);
					updateRunState(option.ref, finalResult);
					tui.requestRender();
					laneControllers.delete(option.ref);
					appendCompareTrace({
						type: "compare-lane-finish",
						runId: compareRunId,
						timestamp: Date.now(),
						requestedScope,
						ref: option.ref,
						servedByRef: finalResult.servedByRef,
						status: finalResult.status,
						errorMessage: finalResult.errorMessage,
						requestedAt: finalResult.requestedAt,
						authReadyAt: finalResult.authReadyAt,
						requestSentAt: finalResult.requestSentAt,
						firstEventAt: finalResult.firstEventAt,
						firstTokenAt: finalResult.firstTokenAt,
						completedAt: finalResult.completedAt,
						durationMs: finalResult.durationMs,
						usedToolNames: finalResult.usedToolNames,
						usedFileEvidence: finalResult.usedFileEvidence,
						usedWebEvidence: finalResult.usedWebEvidence,
						recentToolActivity: finalResult.recentToolActivity,
						ttftMs:
							finalResult.requestSentAt && finalResult.firstTokenAt
								? finalResult.firstTokenAt - finalResult.requestSentAt
								: undefined,
						promptPreview: buildPromptPreview(prompt),
					});
				}),
			);
			stopAutoTimeout();
			stopRenderTicker();
			component.markComplete();
			component.setAnalysisRunning("Analyzing consensus and ranking responses…");
			tui.requestRender();
			try {
				latestAnalysis = (await analyzeCompareResults(ctx, prompt, selectedOptions.map((option) => results.get(option.ref)!), selectedOptions, config, abortController.signal)) ?? undefined;
				if (latestAnalysis) {
					latestAnalysis.behaviorObservations = buildBehaviorObservations({
						runId: compareRunId,
						prompt,
						analysis: latestAnalysis,
						results: selectedOptions.map((option) => results.get(option.ref)!).filter(Boolean),
					});
				}
				component.setAnalysis(latestAnalysis);
			} catch (error) {
				component.setAnalysisError(error instanceof Error ? error.message : String(error));
			}
			const finalBehaviorResults = selectedOptions.map((option) => results.get(option.ref)!).filter(Boolean);
			const automaticBehaviorObservations = latestAnalysis?.behaviorObservations ?? buildBehaviorObservations({
				runId: compareRunId,
				prompt,
				analysis: latestAnalysis,
				results: finalBehaviorResults,
			});
			if (latestAnalysis) latestAnalysis.behaviorObservations = automaticBehaviorObservations;
			const automaticBehaviorPersistence = persistBehaviorObservationsAndCards(automaticBehaviorObservations);
			appendCompareTrace({
				type: "compare-behavior-observations-persisted",
				runId: compareRunId,
				timestamp: Date.now(),
				observationCount: automaticBehaviorObservations.length,
				observationRefs: automaticBehaviorPersistence.observationRefs,
				cardIds: automaticBehaviorPersistence.cardIds,
				observationFile: COMPARE_BEHAVIOR_OBSERVATIONS_FILE,
				cardFile: COMPARE_AGENT_CARDS_FILE,
				cardEventFile: COMPARE_AGENT_CARD_EVENTS_FILE,
				promptPreview: buildPromptPreview(prompt),
			});
			appendCompareTrace({
				type: "compare-run-finish",
				runId: compareRunId,
				timestamp: Date.now(),
				requestedScope,
				timedOut: timeoutTriggered,
				timeoutMs: runOptions.timeoutMs,
				analysis: latestAnalysis,
				results: selectedOptions.map((option) => {
					const result = results.get(option.ref);
					return result
						? {
								ref: result.ref,
								servedByRef: result.servedByRef,
								status: result.status,
								durationMs: result.durationMs,
								requestedAt: result.requestedAt,
								authReadyAt: result.authReadyAt,
								requestSentAt: result.requestSentAt,
								firstEventAt: result.firstEventAt,
								firstTokenAt: result.firstTokenAt,
								completedAt: result.completedAt,
								errorMessage: result.errorMessage,
							}
						: undefined;
				}),
				promptPreview: buildPromptPreview(prompt),
			});
			if (runOptions.autoCloseout === "convex") {
				const finalResults = selectedOptions.map((option) => results.get(option.ref)!).filter(Boolean);
				finish({
					action: { type: "convex-closeout" },
					results: finalResults,
					analysis: latestAnalysis,
					requestedScope,
				});
				return;
			}
			tui.requestRender();
		};

		startRuns().catch((error) => {
			stopAutoTimeout();
			stopRenderTicker();
			component.setGlobalNote(error instanceof Error ? error.message : String(error));
			component.markComplete();
			appendCompareTrace({
				type: "compare-run-error",
				runId: compareRunId,
				timestamp: Date.now(),
				error: error instanceof Error ? error.message : String(error),
				promptPreview: buildPromptPreview(prompt),
			});
			tui.requestRender();
		});

		return {
			render(width: number) {
				return component.render(width);
			},
			invalidate() {
				component.invalidate();
			},
			handleInput(data: string) {
				component.handleInput(data);
				tui.requestRender();
			},
			dispose() {
				stopAutoTimeout();
				stopRenderTicker();
				abortController.abort();
			},
		};
	});
}

interface HeadlessCompareEnvironment {
	transport: any;
	reasoning?: CompareThinkingLevel;
	thinkingBudgets: any;
}

async function runHeadlessLaneAttempt(
	ctx: ExtensionContext,
	prompt: string,
	requestedScope: CompareScope,
	option: CompareModelOption,
	attemptModel: Model<any>,
	isFallback: boolean,
	laneSignal: AbortSignal,
	environment: HeadlessCompareEnvironment,
	onProgress?: (message: string) => void,
): Promise<CompareRunResult> {
	const attemptRef = modelRef(attemptModel);
	const startedAt = Date.now();
	const lanePrompt = option.lanePrompt ?? prompt;
	const context = buildCompareContextForModel(ctx, lanePrompt, requestedScope, attemptModel);
	const base: CompareRunResult = {
		ref: option.ref,
		provider: option.model.provider,
		modelId: option.model.id,
		label: option.label,
		text: "",
		status: "running",
		servedByRef: attemptRef,
		scopeUsed: context.scopeUsed,
		note: [option.routeNote, isFallback ? `fallback:${attemptRef}` : undefined].filter(Boolean).join(" • "),
		requestedAt: startedAt,
	};
	let requestSentAt: number | undefined;
	let firstEventAt: number | undefined;
	let firstTokenAt: number | undefined;
	let text = "";
	let thinking = "";
	const note = (phase?: string) => [base.note, phase].filter(Boolean).join(" • ");

	const auth = isClaudeCliProviderModel(attemptModel)
		? { ok: true, apiKey: "", headers: {} as Record<string, string> }
		: await ctx.modelRegistry.getApiKeyAndHeaders(attemptModel);
	const authReadyAt = Date.now();
	if (!auth.ok) {
		return {
			...base,
			status: "error",
			errorMessage: auth.error,
			durationMs: Date.now() - startedAt,
			note: note("auth failed"),
			authReadyAt,
			completedAt: Date.now(),
		};
	}
	if (laneSignal.aborted) {
		return {
			...base,
			status: "aborted",
			errorMessage: "compare lane aborted before request",
			durationMs: Date.now() - startedAt,
			authReadyAt,
			completedAt: Date.now(),
		};
	}

	try {
		if (isClaudeCliProviderModel(attemptModel)) {
			requestSentAt = Date.now();
			onProgress?.(`${option.ref}: request sent`);
			const compareStream = streamClaudeCliCompare(attemptModel as any, context, {
				signal: laneSignal,
				transport: environment.transport,
				reasoning: environment.reasoning,
				thinkingBudgets: environment.thinkingBudgets,
				maxRetries: 0,
			});
			for await (const event of compareStream) {
				if (!firstEventAt && event.type !== "start") firstEventAt = Date.now();
				if (event.type === "text_delta") {
					text += event.delta;
					if (!firstTokenAt) {
						firstTokenAt = Date.now();
						onProgress?.(`${option.ref}: first token`);
					}
					continue;
				}
				if (event.type === "thinking_delta") {
					thinking += event.delta;
					continue;
				}
				if (event.type === "done") {
					return {
						...base,
						text: extractText(event.message) || text,
						thinking,
						status: "done",
						stopReason: event.message.stopReason,
						usage: event.message.usage,
						durationMs: Date.now() - startedAt,
						note: base.note,
						authReadyAt,
						requestSentAt,
						firstEventAt,
						firstTokenAt,
						completedAt: Date.now(),
					};
				}
				if (event.type === "error") {
					return {
						...base,
						text: extractText(event.error) || text,
						thinking,
						status: event.reason === "aborted" ? "aborted" : "error",
						stopReason: event.error.stopReason,
						errorMessage: event.error.errorMessage,
						usage: event.error.usage,
						durationMs: Date.now() - startedAt,
						note: base.note,
						authReadyAt,
						requestSentAt,
						firstEventAt,
						firstTokenAt,
						completedAt: Date.now(),
					};
				}
			}
			return {
				...base,
				text,
				thinking,
				status: laneSignal.aborted ? "aborted" : "error",
				errorMessage: laneSignal.aborted ? "Aborted" : "Unknown compare stream failure",
				durationMs: Date.now() - startedAt,
				authReadyAt,
				requestSentAt,
				firstEventAt,
				firstTokenAt,
				completedAt: Date.now(),
			};
		}

		const helperResult = await runCompareLaneWithHelperSession({
			ctx,
			model: attemptModel,
			prompt: lanePrompt,
			baseMessages: context.agentMessages,
			signal: laneSignal,
			onUpdate: (update) => {
				if (update.requestSentAt) requestSentAt = update.requestSentAt;
				if (update.firstEventAt) firstEventAt = update.firstEventAt;
				if (update.firstTokenAt) {
					firstTokenAt = update.firstTokenAt;
					onProgress?.(`${option.ref}: first token`);
				}
				if (typeof update.text === "string") text = update.text;
				if (typeof update.thinking === "string") thinking = update.thinking;
				if (update.note) onProgress?.(`${option.ref}: ${update.note}`);
			},
		});

		return {
			...base,
			text: helperResult.text || text,
			thinking: helperResult.thinking || thinking,
			status: helperResult.status,
			stopReason: helperResult.stopReason,
			errorMessage: helperResult.errorMessage,
			usage: helperResult.usage,
			durationMs: Date.now() - startedAt,
			note: note(helperResult.preflightWarnings.join(" • ") || undefined),
			authReadyAt,
			requestSentAt,
			firstEventAt,
			firstTokenAt,
			completedAt: Date.now(),
			usedToolNames: helperResult.usedToolNames,
			usedFileEvidence: helperResult.usedFileEvidence,
			usedWebEvidence: helperResult.usedWebEvidence,
			recentToolActivity: helperResult.recentToolActivity,
		};
	} catch (error) {
		return {
			...base,
			text,
			thinking,
			status: laneSignal.aborted ? "aborted" : "error",
			errorMessage: error instanceof Error ? error.message : String(error),
			durationMs: Date.now() - startedAt,
			authReadyAt,
			requestSentAt,
			firstEventAt,
			firstTokenAt,
			completedAt: Date.now(),
		};
	}
}

async function runHeadlessLaneWithFallbacks(
	ctx: ExtensionContext,
	prompt: string,
	requestedScope: CompareScope,
	option: CompareModelOption,
	laneController: AbortController,
	environment: HeadlessCompareEnvironment,
	onProgress?: (message: string) => void,
): Promise<CompareRunResult> {
	const fallbackModels = getFallbackModelRefs(option.ref)
		.map((fallbackRef) => {
			const [provider, modelId] = fallbackRef.split("/", 2);
			return provider && modelId ? ctx.modelRegistry.find(provider, modelId) : undefined;
		})
		.filter((model): model is Model<any> => Boolean(model));
	const attemptModels: Model<any>[] = [option.model, ...fallbackModels];
	let finalResult: CompareRunResult = {
		ref: option.ref,
		provider: option.model.provider,
		modelId: option.model.id,
		label: option.label,
		text: "",
		status: "pending",
		servedByRef: option.ref,
		note: option.routeNote,
	};
	for (let i = 0; i < attemptModels.length; i++) {
		const attemptModel = attemptModels[i]!;
		if (laneController.signal.aborted) {
			return {
				...finalResult,
				status: "aborted",
				errorMessage: finalResult.errorMessage ?? "compare lane pruned by watchdog",
				completedAt: Date.now(),
			};
		}
		let abortHandler: (() => void) | undefined;
		const attemptPromise = runHeadlessLaneAttempt(ctx, prompt, requestedScope, option, attemptModel, i > 0, laneController.signal, environment, onProgress);
		const abortPromise = new Promise<CompareRunResult>((resolve) => {
			abortHandler = () => resolve({
				...finalResult,
				status: "aborted",
				errorMessage: "compare lane pruned by watchdog",
				completedAt: Date.now(),
			});
			if (laneController.signal.aborted) abortHandler();
			else laneController.signal.addEventListener("abort", abortHandler, { once: true });
		});
		try {
			finalResult = await Promise.race([attemptPromise, abortPromise]);
		} finally {
			if (abortHandler) laneController.signal.removeEventListener("abort", abortHandler);
		}
		if (finalResult.status === "done" || finalResult.status === "aborted") break;
		if (i < attemptModels.length - 1 && shouldTryFallback(finalResult.errorMessage)) {
			onProgress?.(`${option.ref}: ${classifyCompareFailure(finalResult) ?? "error"}; trying fallback`);
			continue;
		}
		break;
	}
	return finalResult;
}

async function runComparePromptHeadless(
	ctx: ExtensionContext,
	prompt: string,
	selectedOptions: CompareModelOption[],
	requestedScope: CompareScope,
	config: CompareConfig,
	runId: string,
	timeoutMs: number | null,
	signal?: AbortSignal,
	onProgress?: (message: string) => void,
): Promise<CompareFlowResult & { timedOut: boolean }> {
	const settings = SettingsManager.create(ctx.cwd, getAgentDir());
	const environment: HeadlessCompareEnvironment = {
		transport: settings.getTransport(),
		reasoning: undefined,
		thinkingBudgets: settings.getThinkingBudgets(),
	};
	const laneRunController = new AbortController();
	let timedOut = false;
	let timeoutTimer: ReturnType<typeof setTimeout> | undefined;
	const externalAbort = () => laneRunController.abort();
	if (signal?.aborted) externalAbort();
	else signal?.addEventListener("abort", externalAbort, { once: true });
	if (timeoutMs && timeoutMs > 0) {
		timeoutTimer = setTimeout(() => {
			timedOut = true;
			onProgress?.(`deadline reached after ${formatDurationHuman(timeoutMs)}; pruning unfinished lanes`);
			appendCompareTrace({
				type: "compare-tool-auto-timeout",
				runId,
				timestamp: Date.now(),
				timeoutMs,
				promptPreview: buildPromptPreview(prompt),
			});
			laneRunController.abort();
		}, timeoutMs);
		(timeoutTimer as { unref?: () => void }).unref?.();
	}
	try {
		appendCompareTrace({
			type: "compare-tool-run-start",
			runId,
			timestamp: Date.now(),
			cwd: ctx.cwd,
			sessionId: ctx.sessionManager.getSessionId(),
			requestedScope,
			timeoutMs,
			selectedRefs: selectedOptions.map((option) => option.ref),
			selectedLaneModels: selectedOptions.map((option) => modelRef(option.model)),
			promptPreview: buildPromptPreview(prompt),
		});
		const settled = await Promise.allSettled(
			selectedOptions.map(async (option) => {
				onProgress?.(`${option.ref}: starting`);
				const laneController = createChildAbortController(laneRunController.signal);
				const result = await runHeadlessLaneWithFallbacks(ctx, prompt, requestedScope, option, laneController, environment, onProgress);
				appendCompareTrace({
					type: "compare-tool-lane-finish",
					runId,
					timestamp: Date.now(),
					requestedScope,
					ref: option.ref,
					servedByRef: result.servedByRef,
					status: result.status,
					errorMessage: result.errorMessage,
					durationMs: result.durationMs,
					promptPreview: buildPromptPreview(prompt),
				});
				return result;
			}),
		);
		const results = settled.map((entry, index) => {
			if (entry.status === "fulfilled") return entry.value;
			const option = selectedOptions[index]!;
			return {
				ref: option.ref,
				provider: option.model.provider,
				modelId: option.model.id,
				label: option.label,
				text: "",
				status: "error" as const,
				errorMessage: entry.reason instanceof Error ? entry.reason.message : String(entry.reason),
				servedByRef: option.ref,
				completedAt: Date.now(),
			};
		});
		onProgress?.("analyzing consensus and ranking responses");
		const analysis = (await analyzeCompareResults(ctx, prompt, results, selectedOptions, config, signal)) ?? undefined;
		if (analysis) {
			analysis.behaviorObservations = buildBehaviorObservations({ runId, prompt, analysis, results });
			persistBehaviorObservationsAndCards(analysis.behaviorObservations);
		}
		appendCompareTrace({
			type: "compare-tool-run-finish",
			runId,
			timestamp: Date.now(),
			requestedScope,
			timedOut,
			timeoutMs,
			analysis,
			results: results.map((result) => ({
				ref: result.ref,
				servedByRef: result.servedByRef,
				status: result.status,
				durationMs: result.durationMs,
				errorMessage: result.errorMessage,
			})),
			promptPreview: buildPromptPreview(prompt),
		});
		return { action: { type: "convex-closeout" }, results, analysis, requestedScope, timedOut };
	} finally {
		if (timeoutTimer) clearTimeout(timeoutTimer);
		signal?.removeEventListener("abort", externalAbort);
	}
}

async function synthesizeResultsHeadless(
	ctx: ExtensionContext,
	prompt: string,
	results: CompareRunResult[],
	compareOptions: CompareModelOption[],
	analysis?: CompareAnalysis,
	preferredSynthesisRef?: string,
	config: CompareConfig = {},
	signal?: AbortSignal,
): Promise<CompareArtifactDetails["synthesis"] | null> {
	const synthModel = chooseAuxModel(ctx, compareOptions, config, preferredSynthesisRef);
	if (!synthModel) return null;
	const auth = await ctx.modelRegistry.getApiKeyAndHeaders(synthModel);
	if (!auth.ok) return null;
	const startedAt = Date.now();
	const scoreLine = analysis?.scores?.length
		? `Judge scores: ${analysis.scores.map((entry) => `${entry.ref}=${entry.score}`).join(", ")}`
		: undefined;
	const failureLines = compareFailureLines(results);
	const userText = [
		`Prompt: ${prompt}`,
		analysis?.recommendedRef ? `Winner (graft base): ${analysis.recommendedRef}` : undefined,
		analysis?.rubric?.must?.length ? `Rubric must:\n- ${analysis.rubric.must.join("\n- ")}` : undefined,
		analysis?.rubric?.mustNot?.length ? `Rubric must-not:\n- ${analysis.rubric.mustNot.join("\n- ")}` : undefined,
		scoreLine,
		analysis?.consensus?.length ? `Consensus:\n- ${analysis.consensus.join("\n- ")}` : undefined,
		analysis?.disagreements?.length ? `Disagreements:\n- ${analysis.disagreements.join("\n- ")}` : undefined,
		analysis?.contradictions?.length ? `Contradictions to resolve by evidence (never average):\n- ${analysis.contradictions.join("\n- ")}` : undefined,
		failureLines.length ? `Failed/pruned lanes (be failure-aware; use successful lanes, do not average in failures):\n${failureLines.join("\n")}` : undefined,
		...results.map((result) => `## ${result.ref}${result.note ? ` (${result.note})` : ""}\n${result.text || result.errorMessage || "(no output)"}`),
	]
		.filter(Boolean)
		.join("\n\n");
	const response = await completeSimple(
		synthModel,
		{
			systemPrompt: SYNTHESIS_SYSTEM_PROMPT,
			messages: [
				{
					role: "user",
					content: [{ type: "text", text: userText }],
					timestamp: Date.now(),
				},
			],
		},
		{
			apiKey: auth.apiKey,
			headers: auth.headers,
			signal,
		},
	);
	if (response.stopReason === "aborted") return null;
	return {
		modelRef: modelRef(synthModel),
		modelLabel: modelRef(synthModel),
		text: extractText(response),
		usage: response.usage,
		durationMs: Date.now() - startedAt,
	};
}

function buildCompareToolText(details: CompareArtifactDetails, timeoutDecision: CompareTimeoutDecision, timedOut: boolean): string {
	const failureLines = compareFailureLines(details.results);
	return [
		"Convex compare complete. Use this result as tool evidence; answer the user from the closeout below.",
		`Deadline: ${timeoutDecision.timeoutMs ? formatDurationHuman(timeoutDecision.timeoutMs) : "off"} (${timeoutDecision.source}${timeoutDecision.plannerRef ? ` via ${timeoutDecision.plannerRef}` : ""}${timeoutDecision.rationale ? ` — ${timeoutDecision.rationale}` : ""})`,
		timedOut ? "Watchdog pruned unfinished lanes; successful lanes were still judged/closed out." : undefined,
		details.winnerRef ?? details.analysis?.recommendedRef ? `Winner/ref: ${details.winnerRef ?? details.analysis?.recommendedRef}` : undefined,
		details.synthesis?.modelLabel ? `Closeout model: ${details.synthesis.modelLabel}` : undefined,
		failureLines.length ? `Failed/pruned lanes:\n${failureLines.join("\n")}` : undefined,
		"",
		details.synthesis?.text ? details.synthesis.text : buildAppendAllContext(details),
	]
		.filter(Boolean)
		.join("\n\n");
}

async function synthesizeResults(
	ctx: ExtensionContext,
	prompt: string,
	results: CompareRunResult[],
	compareOptions: CompareModelOption[],
	analysis?: CompareAnalysis,
	preferredSynthesisRef?: string,
	config: CompareConfig = {},
): Promise<CompareArtifactDetails["synthesis"] | null> {
	const synthModel = chooseAuxModel(ctx, compareOptions, config, preferredSynthesisRef);
	if (!synthModel) {
		ctx.ui.notify("No suitable closeout model available", "error");
		return null;
	}

	const startedAt = Date.now();
	return ctx.ui.custom<CompareArtifactDetails["synthesis"] | null>((tui, theme, _kb, done) => {
		const loader = new BorderedLoader(tui, theme, `Picking winner → pruning dominated lanes → grafting convex closeout with ${modelRef(synthModel)}...`);
		loader.onAbort = () => done(null);

		const doWork = async () => {
			const auth = await ctx.modelRegistry.getApiKeyAndHeaders(synthModel);
			if (!auth.ok) throw new Error(auth.error);
			const scoreLine = analysis?.scores?.length
				? `Judge scores: ${analysis.scores.map((entry) => `${entry.ref}=${entry.score}`).join(", ")}`
				: undefined;
			const failureLines = compareFailureLines(results);
			const userText = [
				`Prompt: ${prompt}`,
				analysis?.recommendedRef ? `Winner (graft base): ${analysis.recommendedRef}` : undefined,
				analysis?.rubric?.must?.length ? `Rubric must:\n- ${analysis.rubric.must.join("\n- ")}` : undefined,
				analysis?.rubric?.mustNot?.length ? `Rubric must-not:\n- ${analysis.rubric.mustNot.join("\n- ")}` : undefined,
				scoreLine,
				analysis?.consensus?.length ? `Consensus:\n- ${analysis.consensus.join("\n- ")}` : undefined,
				analysis?.disagreements?.length ? `Disagreements:\n- ${analysis.disagreements.join("\n- ")}` : undefined,
				analysis?.contradictions?.length ? `Contradictions to resolve by evidence (never average):\n- ${analysis.contradictions.join("\n- ")}` : undefined,
				failureLines.length ? `Failed/pruned lanes (be failure-aware; use successful lanes, do not average in failures):\n${failureLines.join("\n")}` : undefined,
				...results.map((result) => `## ${result.ref}${result.note ? ` (${result.note})` : ""}\n${result.text || result.errorMessage || "(no output)"}`),
			]
				.filter(Boolean)
				.join("\n\n");
			const response = await completeSimple(
				synthModel,
				{
					systemPrompt: SYNTHESIS_SYSTEM_PROMPT,
					messages: [
						{
							role: "user",
							content: [{ type: "text", text: userText }],
							timestamp: Date.now(),
						},
					],
				},
				{
					apiKey: auth.apiKey,
					headers: auth.headers,
					signal: loader.signal,
				},
			);

			if (response.stopReason === "aborted") return null;
			return {
				modelRef: modelRef(synthModel),
				modelLabel: modelRef(synthModel),
				text: extractText(response),
				usage: response.usage,
				durationMs: Date.now() - startedAt,
			};
		};

		doWork()
			.then(done)
			.catch((error) => {
				ctx.ui.notify(error instanceof Error ? error.message : String(error), "error");
				done(null);
			});

		return loader;
	});
}

function sendArtifactMessage(pi: ExtensionAPI, details: CompareArtifactDetails, display = true) {
	const content =
		details.kind === "append-all" || details.kind === "partial"
			? buildAppendAllContext(details)
			: details.kind === "synth"
				? buildSynthesisContext(details)
				: buildWinnerContext(details);
	pi.sendMessage({ customType: ARTIFACT_MESSAGE_TYPE, content, display, details });
}

function sendContinuationContext(pi: ExtensionAPI, details: CompareArtifactDetails) {
	pi.sendMessage({
		customType: CONTEXT_MESSAGE_TYPE,
		content: buildWinnerContinuationContext(details),
		display: false,
		details: { winnerRef: details.winnerRef, kind: details.kind, timestamp: details.timestamp },
	});
}

function buildConvexIntegrationPrompt(details: CompareArtifactDetails): string {
	const winnerRef = details.winnerRef ?? details.analysis?.recommendedRef ?? "judge-selected winner";
	const contradictions = details.analysis?.contradictions?.length
		? details.analysis.contradictions.map((item) => `- ${item}`).join("\n")
		: "- none flagged by the judge";
	const failureLines = compareFailureLines(details.results);
	return [
		"Integrate the automatic convex closeout artifact above into the live session response.",
		"Frame: Pareto frontier / dominated; attestation / provenance; counterfactual.",
		"Why this frame: keep the non-dominated winner, preserve source/proof limits, and show what changes because of the compare instead of averaging candidates.",
		"",
		`Winner/ref: ${winnerRef}`,
		details.synthesis?.modelLabel ? `Closeout model: ${details.synthesis.modelLabel}` : undefined,
		details.synthesis?.text ? `Closeout text to integrate:\n${limitText(details.synthesis.text, MAX_CONTINUATION_CHARS)}` : undefined,
		"Contradictions to preserve or resolve:",
		contradictions,
		failureLines.length ? "Failed/pruned lanes to treat as gaps, not answers:" : undefined,
		failureLines.length ? failureLines.join("\n") : undefined,
		"",
		"Respond now with:",
		"- Integrated answer / next move: the answer or action this session should take now.",
		"- Grafts kept: only loser ideas that improve the winner on the rubric.",
		"- Pruned/dominated ideas: what not to carry forward and why.",
		"- Proof / provenance / gaps: exact evidence, validation, assumptions, remaining blockers, and any provider/funds/auth/timeout failures.",
		"",
		"Do not rerun compare. Do not ask the user unless a true blocker remains; otherwise proceed with the best integrated response from successful lanes and name failed lanes as gaps.",
	]
		.filter((line): line is string => typeof line === "string")
		.join("\n");
}

function sendConvexIntegrationPrompt(pi: ExtensionAPI, details: CompareArtifactDetails) {
	pi.sendMessage(
		{
			customType: CONTEXT_MESSAGE_TYPE,
			content: buildConvexIntegrationPrompt(details),
			display: false,
			details: { kind: "convex-integration-prompt", timestamp: Date.now(), winnerRef: details.winnerRef },
		},
		{ deliverAs: "followUp", triggerTurn: true },
	);
}

async function maybeSwitchToWinner(
	pi: ExtensionAPI,
	ctx: ExtensionContext,
	ref: string,
	compareOptions?: CompareModelOption[],
) {
	if (isClaudeCliProviderRef(baseRefOf(ref)) || compareOptions?.some((option) => option.ref === ref && isClaudeCliProviderModel(option.model))) {
		ctx.ui.notify("Claude Code compare lanes are read-only transports and cannot become the active session model", "warning");
		return false;
	}
	const [provider, modelId] = baseRefOf(ref).split("/", 2);
	if (!provider || !modelId) return false;
	const model = ctx.modelRegistry.find(provider, modelId);
	if (!model) {
		ctx.ui.notify(`Winner model not found: ${ref}`, "warning");
		return false;
	}
	const success = await pi.setModel(model);
	if (!success) {
		ctx.ui.notify(`Could not switch to ${ref}`, "warning");
		return false;
	}
	return true;
}

function mergeState(config: CompareConfig, current: PersistedCompareState | undefined, patch: Partial<PersistedCompareState>): PersistedCompareState {
	return {
		...defaultState(config),
		...(current ?? {}),
		...patch,
	};
}

async function startCompareFlow(pi: ExtensionAPI, ctx: ExtensionContext, runtimeState: PersistedCompareState, options?: CompareStartOptions): Promise<void> {
	if (!ctx.hasUI) {
		ctx.ui.notify("compare-models requires interactive mode", "error");
		return;
	}
	if (!ctx.isIdle()) {
		ctx.ui.notify("Wait for the current response to finish before comparing models", "warning");
		return;
	}

	const config = readCompareConfig(ctx.cwd);
	let localState = runtimeState;
	const rememberState = (patch: Partial<PersistedCompareState>) => {
		localState = mergeState(config, localState, patch);
		options?.onSelectionRemember?.(patch);
	};
	const prompt = options?.promptOverride?.trim() || ctx.ui.getEditorText().trim();
	if (!prompt) {
		ctx.ui.notify("Type a prompt first, then run /cmp or /compare-models", "warning");
		return;
	}
	rememberState({
		lastRoutedPrompt: prompt,
		lastCanceledPrompt: undefined,
		promptHistory: recordPromptHistoryEntry(localState.promptHistory ?? [], prompt, "routed"),
	});

	const allOptions = buildModelOptions(ctx);
	if (allOptions.length === 0) {
		ctx.ui.notify("No compare models are available", "error");
		return;
	}
	if (!allOptions.some((option) => isRunnableCompareOption(ctx, option, localState))) {
		ctx.ui.notify("No authenticated or Claude-CLI-routable compare models are available", "error");
		return;
	}

	const presetRefs = options?.presetName ? choosePresetRefs(ctx, allOptions, localState, config, options.presetName) : null;
	if (options?.presetName && !presetRefs) {
		const availablePresets = Object.keys(config.presets ?? {});
		const presetExists = Boolean(config.presets?.[options.presetName]);
		ctx.ui.notify(
			presetExists
				? `Compare preset "${options.presetName}" has no authenticated or Claude-CLI-routable lanes`
				: availablePresets.length > 0
					? `Unknown compare preset "${options.presetName}". Available: ${availablePresets.join(", ")}`
					: `Unknown compare preset "${options.presetName}" and no presets are configured`,
			"warning",
		);
		return;
	}

	const initialRefs = presetRefs ?? chooseDefaultRefs(ctx, allOptions, localState, config);
	const selectedRefs = options?.skipSelector ? initialRefs : await showModelSelector(ctx, prompt, allOptions, initialRefs);
	if (!selectedRefs || selectedRefs.length === 0) {
		rememberState({
			lastCanceledPrompt: prompt,
			promptHistory: recordPromptHistoryEntry(localState.promptHistory ?? [], prompt, "canceled"),
		});
		return;
	}
	const rawSelectedOptions = selectedRefs
		.map((ref) => allOptions.find((option) => option.ref === ref))
		.filter((option): option is CompareModelOption => Boolean(option));
	const initialSkippedOptions = rawSelectedOptions.filter((option) => !isRunnableCompareOption(ctx, option, localState));
	const preflightOptions = rawSelectedOptions.filter((option) => isRunnableCompareOption(ctx, option, localState));
	const { runnable: selectedOptions, skipped: authSkippedOptions } = await preflightSelectedCompareOptions(ctx, preflightOptions, localState);
	const skippedOptions = [...initialSkippedOptions, ...authSkippedOptions];
	if (skippedOptions.length > 0) {
		ctx.ui.notify(
			`Skipping unavailable compare lane(s): ${skippedOptions.map((option) => option.ref).join(", ")}`,
			"warning",
		);
	}
	if (selectedOptions.length === 0) {
		ctx.ui.notify("No valid authenticated models selected", "warning");
		return;
	}

	const requestedScope =
		options?.scopeOverride ??
		(localState.defaultScope ?? config.defaultScope ?? DEFAULT_SCOPE);
	const chosenScope = options?.skipScopeSelector
		? requestedScope
		: await showScopeSelector(ctx, requestedScope);
	if (!chosenScope) {
		rememberState({
			lastCanceledPrompt: prompt,
			promptHistory: recordPromptHistoryEntry(localState.promptHistory ?? [], prompt, "canceled"),
		});
		return;
	}

	rememberState({ lastSelectedRefs: selectedOptions.map((option) => option.ref) });

	const anthropicRoute = getAnthropicCompareRoute(localState);
	const routedOptions = maybeRouteSelectedOptionsThroughClaudeCli(pi, ctx, selectedOptions, anthropicRoute);

	const frameLibrary = config.frames ?? {};
	const frames: CompareFrame[] = (options?.frameIds ?? [])
		.map((id) => (frameLibrary[id] ? { id, brief: frameLibrary[id] } : undefined))
		.filter((frame): frame is CompareFrame => Boolean(frame));
	if ((options?.frameIds?.length ?? 0) > 0 && frames.length === 0) {
		ctx.ui.notify("Requested frames not found in compare-models.json `frames` — running unframed", "warning");
	}
	let compareOptions = expandOptionsWithFrames(routedOptions, frames, prompt);
	if (frames.length > 0 && routedOptions.length * frames.length > MAX_SELECTED_MODELS) {
		ctx.ui.notify(
			`frames × models = ${routedOptions.length * frames.length} lanes — capped at ${compareOptions.length}; use a smaller preset for full frame coverage`,
			"warning",
		);
	}

	const runId = `${Date.now()}-${Math.random().toString(36).slice(2, 8)}`;
	const calibration = Boolean(localState.calibrationMode);
	const requestedAutoCloseout = options?.autoCloseout ?? localState.autoCloseout ?? "convex";
	const autoCloseout: CompareAutoCloseoutMode = calibration ? "off" : requestedAutoCloseout;
	if (calibration && requestedAutoCloseout === "convex") {
		ctx.ui.notify("Calibration mode disables automatic convex closeout so you can pick before seeing the judge verdict", "info");
	}
	const frameIds = frames.map((frame) => frame.id);
	const currentPhase: "single" = "single";
	ctx.ui.setStatus("multi-model-compare-running", ctx.ui.theme.fg("accent", "compare:asking model for deadline"));
	const timeoutDecision = await resolveCompareTimeoutDecision(ctx, config, prompt, compareOptions, chosenScope, options?.timeoutMs);
	let currentTimeoutMs = timeoutDecision.timeoutMs;
	appendCompareTrace({
		type: "compare-timeout-decision",
		runId,
		timestamp: Date.now(),
		source: timeoutDecision.source,
		plannerRef: timeoutDecision.plannerRef,
		timeoutMs: timeoutDecision.timeoutMs,
		rationale: timeoutDecision.rationale,
		promptPreview: buildPromptPreview(prompt),
	});
	if (timeoutDecision.source === "safety") {
		ctx.ui.notify(`Compare deadline planner unavailable; using safety watchdog ${formatDurationHuman(currentTimeoutMs ?? SAFETY_COMPARE_TIMEOUT_MS)}`, "warning");
	}

	const recordCompareOutcome = (input: {
		flow: CompareFlowResult;
		action: string;
		chosenRef?: string;
		switchModel?: boolean;
		survivors?: string[];
		synthesis?: CompareArtifactDetails["synthesis"];
		outcome?: string;
	}) => {
		const analysis = input.flow.analysis;
		const findScore = (ref: string) => analysis?.scores?.find((entry) => entry.ref === ref);
		const behaviorObservations = analysis?.behaviorObservations ?? buildBehaviorObservations({
			runId,
			prompt,
			analysis,
			results: input.flow.results,
		});
		if (analysis) analysis.behaviorObservations = behaviorObservations;
		const behaviorPersistence = persistBehaviorObservationsAndCards(behaviorObservations);
		appendCompareLedger({
			schemaVersion: COMPARE_LEDGER_SCHEMA_VERSION,
			kind: "compare",
			runId,
			ts: new Date().toISOString(),
			sessionId: ctx.sessionManager.getSessionId(),
			cwd: ctx.cwd,
			promptPreview: buildPromptPreview(prompt),
			scope: input.flow.requestedScope,
			phase: currentPhase,
			frames: frameIds,
			timeoutMs: currentTimeoutMs,
			taskShape: analysis?.taskShape ?? null,
			lanes: input.flow.results.map((result) => ({
				ref: result.ref,
				baseRef: baseRefOf(result.ref),
				frame: result.ref.includes(FRAME_REF_SEPARATOR) ? result.ref.slice(result.ref.indexOf(FRAME_REF_SEPARATOR) + 1) : null,
				servedByRef: result.servedByRef ?? null,
				status: result.status,
				durationMs: result.durationMs ?? null,
				usage: result.usage
					? { input: result.usage.input ?? null, output: result.usage.output ?? null, costTotal: result.usage.cost?.total ?? null }
					: null,
				judgeScore: findScore(result.ref)?.score ?? null,
				bestIdea: findScore(result.ref)?.bestIdea ?? null,
			})),
			behavior: {
				observationSchema: BEHAVIOR_OBSERVATION_SCHEMA_VERSION,
				observationCount: behaviorObservations.length,
				observationRefs: behaviorPersistence.observationRefs,
				cardIds: behaviorPersistence.cardIds,
				observationFile: COMPARE_BEHAVIOR_OBSERVATIONS_FILE,
				cardFile: COMPARE_AGENT_CARDS_FILE,
				cardEventFile: COMPARE_AGENT_CARD_EVENTS_FILE,
			},
			judge: analysis
				? {
						ref: analysis.judgeRef ?? null,
						decorrelated: analysis.judgeDecorrelated ?? null,
						rubric: analysis.rubric ?? null,
						recommendedRef: analysis.recommendedRef ?? null,
						recommendationReason: analysis.recommendationReason ?? null,
						consensus: analysis.consensus,
						disagreements: analysis.disagreements,
						contradictions: analysis.contradictions ?? [],
					}
				: null,
			human: {
				action: input.action,
				chosenRef: input.chosenRef ?? null,
				agreedWithJudge:
					input.chosenRef && analysis?.recommendedRef ? input.chosenRef === analysis.recommendedRef : null,
				switchModel: input.switchModel ?? null,
				calibration,
				survivors: input.survivors ?? null,
			},
			synth: input.synthesis
				? {
						modelRef: input.synthesis.modelRef,
						durationMs: input.synthesis.durationMs ?? null,
						usage: input.synthesis.usage
							? {
									input: input.synthesis.usage.input ?? null,
									output: input.synthesis.usage.output ?? null,
									costTotal: input.synthesis.usage.cost?.total ?? null,
								}
							: null,
						textChars: input.synthesis.text.length,
					}
				: null,
			outcome: input.outcome ?? "applied",
		});
	};

	const chooseWinnerRef = (flow: CompareFlowResult): string | undefined => {
		const validRefs = new Set(flow.results.map((result) => result.ref));
		if (flow.analysis?.recommendedRef && validRefs.has(flow.analysis.recommendedRef)) return flow.analysis.recommendedRef;
		const scored = [...(flow.analysis?.scores ?? [])]
			.filter((entry) => validRefs.has(entry.ref))
			.sort((a, b) => b.score - a.score)[0];
		if (scored) return scored.ref;
		return flow.results.find((result) => result.status === "done")?.ref ?? flow.results[0]?.ref;
	};

	const notifyCalibrationVerdict = (chosenRef: string, analysis: CompareAnalysis | undefined) => {
		if (!calibration || !analysis?.recommendedRef) return;
		const agreed = chosenRef === analysis.recommendedRef;
		ctx.ui.notify(
			agreed
				? `Calibration: judge agreed (also picked ${analysis.recommendedRef})`
				: `Calibration: judge disagreed — judge picked ${analysis.recommendedRef}${analysis.recommendationReason ? ` (${analysis.recommendationReason})` : ""}`,
			agreed ? "success" : "warning",
		);
	};

	const timeoutStatus = currentTimeoutMs ? ` ⏱${timeoutDecision.source === "model" ? "model:" : ""}${formatDurationHuman(currentTimeoutMs)}` : " ⏱off";
	ctx.ui.setStatus("multi-model-compare-running", ctx.ui.theme.fg("accent", `compare:${compareOptions.length}${frames.length > 0 ? ` ⊞${frames.length}` : ""}${autoCloseout === "convex" ? " → convex" : ""}${timeoutStatus}`));
	let compareResult = await runComparePrompt(pi, ctx, prompt, compareOptions, localState, chosenScope, config, {
		runId,
		phase: currentPhase,
		calibration,
		autoCloseout,
		timeoutMs: currentTimeoutMs,
	});
	ctx.ui.setStatus("multi-model-compare-running", undefined);

	if (!compareResult || !compareResult.action) {
		rememberState({
			lastCanceledPrompt: prompt,
			promptHistory: recordPromptHistoryEntry(localState.promptHistory ?? [], prompt, "canceled"),
		});
		return;
	}

	if (compareResult.action.type === "convex-closeout") {
		const successfulResults = compareResult.results.filter((result) => result.status === "done" && result.text.trim());
		if (successfulResults.length === 0) {
			const details: CompareArtifactDetails = {
				kind: "partial",
				prompt,
				timestamp: Date.now(),
				requestedScope: chosenScope,
				results: compareResult.results,
				analysis: compareResult.analysis,
				frameIds,
				phase: currentPhase,
			};
			sendArtifactMessage(pi, details, false);
			recordCompareOutcome({ flow: compareResult, action: "convex-closeout-fallback", outcome: "no-successful-lanes" });
			sendConvexIntegrationPrompt(pi, details);
			ctx.ui.notify("No successful compare lanes; emitted failure-aware closeout and queued integration", "warning");
			return;
		}
		const winnerRef = chooseWinnerRef(compareResult);
		const synthesis = await synthesizeResults(ctx, prompt, compareResult.results, compareOptions, compareResult.analysis, localState.preferredSynthesisRef, config);
		if (synthesis) {
			const details: CompareArtifactDetails = {
				kind: "synth",
				prompt,
				timestamp: Date.now(),
				requestedScope: chosenScope,
				results: compareResult.results,
				analysis: compareResult.analysis,
				winnerRef,
				frameIds,
				phase: currentPhase,
				synthesis,
			};
			sendArtifactMessage(pi, details, false);
			recordCompareOutcome({ flow: compareResult, action: "convex-closeout", chosenRef: winnerRef, synthesis });
			sendConvexIntegrationPrompt(pi, details);
			ctx.ui.notify(`Convex closeout integrated${winnerRef ? ` from ${winnerRef}` : ""}`, "success");
			return;
		}
		if (winnerRef) {
			const details: CompareArtifactDetails = {
				kind: "winner",
				prompt,
				timestamp: Date.now(),
				requestedScope: chosenScope,
				results: compareResult.results,
				analysis: compareResult.analysis,
				winnerRef,
				frameIds,
				phase: currentPhase,
			};
			sendArtifactMessage(pi, details, false);
			recordCompareOutcome({ flow: compareResult, action: "convex-closeout-fallback", chosenRef: winnerRef, outcome: "closeout-model-unavailable-winner-fallback" });
			sendConvexIntegrationPrompt(pi, details);
			ctx.ui.notify(`Closeout model unavailable; emitted winner ${winnerRef} and queued integration`, "warning");
			return;
		}
		const details: CompareArtifactDetails = {
			kind: "append-all",
			prompt,
			timestamp: Date.now(),
			requestedScope: chosenScope,
			results: compareResult.results,
			analysis: compareResult.analysis,
			frameIds,
			phase: currentPhase,
		};
		sendArtifactMessage(pi, details, false);
		recordCompareOutcome({ flow: compareResult, action: "convex-closeout-fallback", outcome: "closeout-model-and-winner-unavailable-append-all" });
		sendConvexIntegrationPrompt(pi, details);
		ctx.ui.notify("Closeout model unavailable; emitted all compare results and queued integration", "warning");
		return;
	}

	if (compareResult.action.type === "append-all") {
		sendArtifactMessage(pi, {
			kind: "append-all",
			prompt,
			timestamp: Date.now(),
			requestedScope: chosenScope,
			results: compareResult.results,
			analysis: compareResult.analysis,
			frameIds,
			phase: currentPhase,
		});
		recordCompareOutcome({ flow: compareResult, action: "append-all" });
		ctx.ui.notify(`Appended ${compareResult.results.length} model opinions`, "success");
		return;
	}

	if (compareResult.action.type === "cancel-keep") {
		sendArtifactMessage(pi, {
			kind: "partial",
			prompt,
			timestamp: Date.now(),
			requestedScope: chosenScope,
			results: compareResult.results,
			analysis: compareResult.analysis,
			frameIds,
			phase: currentPhase,
		});
		recordCompareOutcome({ flow: compareResult, action: "cancel-keep", outcome: "canceled-kept" });
		ctx.ui.notify(`Saved ${compareResult.results.length} finished/partial compare result(s) before cancel`, "success");
		return;
	}

	if (compareResult.action.type === "pick-winner") {
		const details: CompareArtifactDetails = {
			kind: "winner",
			prompt,
			timestamp: Date.now(),
			requestedScope: chosenScope,
			results: compareResult.results,
			analysis: compareResult.analysis,
			winnerRef: compareResult.action.ref,
			switchModel: compareResult.action.switchModel,
			frameIds,
			phase: currentPhase,
		};
		sendArtifactMessage(pi, details);
		recordCompareOutcome({
			flow: compareResult,
			action: "pick-winner",
			chosenRef: compareResult.action.ref,
			switchModel: compareResult.action.switchModel,
		});
		notifyCalibrationVerdict(compareResult.action.ref, compareResult.analysis);
		if (compareResult.action.switchModel) await maybeSwitchToWinner(pi, ctx, compareResult.action.ref, compareOptions);
		ctx.ui.notify(`Picked winner: ${compareResult.action.ref}`, "success");
		return;
	}

	if (compareResult.action.type === "continue-winner") {
		const details: CompareArtifactDetails = {
			kind: "winner-continue",
			prompt,
			timestamp: Date.now(),
			requestedScope: chosenScope,
			results: compareResult.results,
			analysis: compareResult.analysis,
			winnerRef: compareResult.action.ref,
			switchModel: compareResult.action.switchModel,
			frameIds,
			phase: currentPhase,
		};
		sendArtifactMessage(pi, details);
		sendContinuationContext(pi, details);
		recordCompareOutcome({
			flow: compareResult,
			action: "continue-winner",
			chosenRef: compareResult.action.ref,
			switchModel: compareResult.action.switchModel,
		});
		notifyCalibrationVerdict(compareResult.action.ref, compareResult.analysis);
		if (compareResult.action.switchModel) await maybeSwitchToWinner(pi, ctx, compareResult.action.ref, compareOptions);
		ctx.ui.notify(`Winner pinned into future context: ${compareResult.action.ref}`, "success");
		return;
	}

}

export default function multiModelCompareExtension(pi: ExtensionAPI) {
	let runtimeState: PersistedCompareState = defaultState({});
	pi.registerFlag(CLAUDE_CLI_COMPARE_FLAG, {
		description: "Force Anthropic/Fable compare routing through the local Claude Code subscription harness",
		type: "boolean",
		default: false,
	});

	const ensureCliRouteAvailable = (ctx: ExtensionContext): boolean => {
		const availability = ensureClaudeCliCompareProvider(pi);
		if (!availability.ok) {
			ctx.ui.notify(
				`Claude Code compare route is unavailable${availability.reason ? `: ${availability.reason}` : ""}`,
				"warning",
			);
			return false;
		}
		return true;
	};

	const setAnthropicRoute = (ctx: ExtensionContext, route: AnthropicCompareRoute) => {
		if (route === "cli" && !ensureCliRouteAvailable(ctx)) return false;
		persistState(ctx, { anthropicRoute: route, anthropicRoutePreferenceVersion: ANTHROPIC_COMPARE_ROUTE_PREF_VERSION });
		ctx.ui.notify(`Anthropic compare route set to ${anthropicCompareRouteLabel(route)}`, "success");
		return true;
	};

	const updateStatus = (ctx: ExtensionContext) => {
		const sticky = runtimeState.stickyMode ? ctx.ui.theme.fg("accent", "cmp:on") : ctx.ui.theme.fg("dim", "cmp");
		const route = ctx.ui.theme.fg(
			getAnthropicCompareRoute(runtimeState) === "cli" ? "accent" : "dim",
			`anth:${anthropicCompareRouteLabel(getAnthropicCompareRoute(runtimeState))}`,
		);
		const closeout = ctx.ui.theme.fg(runtimeState.autoCloseout === "convex" ? "accent" : "dim", autoCloseoutLabel(runtimeState.autoCloseout));
		ctx.ui.setStatus("multi-model-compare-ready", `${sticky} ${route} ${closeout} ${scopeLabel(runtimeState.defaultScope ?? DEFAULT_SCOPE)} /cmp`);
	};

	const persistState = (ctx: ExtensionContext, patch: Partial<PersistedCompareState>) => {
		const config = readCompareConfig(ctx.cwd);
		runtimeState = mergeState(config, runtimeState, patch);
		pi.appendEntry<PersistedCompareState>(STATE_ENTRY_TYPE, runtimeState);
		updateStatus(ctx);
	};

	const restoreState = (ctx: ExtensionContext) => {
		runtimeState = restoreCompareState(ctx, readCompareConfig(ctx.cwd));
		updateStatus(ctx);
	};

	const restoreRememberedPrompt = (ctx: ExtensionContext) => {
		const prompt = runtimeState.lastCanceledPrompt?.trim() || runtimeState.lastRoutedPrompt?.trim();
		if (!prompt) {
			ctx.ui.notify("No remembered compare prompt yet", "info");
			return;
		}
		ctx.ui.setEditorText(prompt);
		const source = runtimeState.lastCanceledPrompt?.trim() ? "last canceled compare prompt" : "last compare prompt";
		ctx.ui.notify(`Restored ${source} to the editor`, "success");
	};

	const restorePromptFromHistory = async (ctx: ExtensionContext) => {
		const history = runtimeState.promptHistory ?? [];
		if (history.length === 0) {
			ctx.ui.notify("No compare prompt history yet", "info");
			return;
		}
		const labels = history.map((entry) => {
			const stamp = new Date(entry.timestamp).toLocaleString();
			const status = entry.status === "canceled" ? "canceled" : "routed";
			return `[${status}] ${stamp} — ${buildPromptPreview(entry.prompt)}`;
		});
		const selected = await ctx.ui.select("Restore compare prompt history", labels);
		if (!selected) return;
		const index = labels.indexOf(selected);
		const entry = index >= 0 ? history[index] : undefined;
		if (!entry) return;
		ctx.ui.setEditorText(entry.prompt);
		ctx.ui.notify(`Restored ${entry.status} compare prompt to the editor`, "success");
	};

	pi.registerMessageRenderer<CompareArtifactDetails>(ARTIFACT_MESSAGE_TYPE, (message, { expanded }, theme) => {
		const details = message.details as CompareArtifactDetails | undefined;
		const box = new Box(1, 1, (text) => theme.bg("customMessageBg", text));
		if (!details) {
			box.addChild(new Text(typeof message.content === "string" ? message.content : "Model compare artifact", 0, 0));
			return box;
		}

		const container = new Container();
		const headerLabel =
			details.kind === "append-all"
				? "Model Compare"
				: details.kind === "partial"
					? "Model Compare · Partial Save"
					: details.kind === "synth"
						? "Model Compare · Convex Closeout"
						: details.kind === "winner-continue"
							? "Model Compare · Continue from Winner"
							: "Model Compare · Winner";
		container.addChild(new Text(theme.fg("accent", theme.bold(headerLabel)), 0, 0));
		container.addChild(new Text(theme.fg("muted", `Prompt: ${buildPromptPreview(details.prompt)}`), 0, 0));
		container.addChild(new Text(theme.fg("dim", `Scope: ${scopeLabel(details.requestedScope)}`), 0, 0));

		if (!expanded) {
			const summaryLines: string[] = [];
			if (details.analysis?.recommendedRef) summaryLines.push(`${theme.fg("success", "Recommended")}: ${details.analysis.recommendedRef}`);
			if (details.kind !== "append-all" && details.winnerRef) summaryLines.push(`${theme.fg("success", "Winner")}: ${details.winnerRef}`);
			if (details.kind === "synth" && details.synthesis) summaryLines.push(`${theme.fg("success", "Convex closeout")}: ${details.synthesis.modelLabel}`);
			const behaviorPreview = (details.analysis?.behaviorObservations ?? [])
				.filter((observation) => isFrontendBehaviorTask(observation.task_type))
				.slice(0, 3)
				.map((observation) => `${observation.model_or_agent} v${observation.scores.visual_distinctiveness}/d${observation.scores.domain_fit}/scope${observation.scores.frontend_scope_discipline}`);
			if (behaviorPreview.length > 0) summaryLines.push(`${theme.fg("warning", "FE behavior")}: ${behaviorPreview.join(" • ")}`);
			details.results.forEach((result) => {
				const usage = formatUsage(result.usage);
				summaryLines.push(`• ${result.label}${usage ? ` ${theme.fg("dim", `(${usage})`)}` : ""}`);
			});
			container.addChild(new Spacer(1));
			container.addChild(new Text(summaryLines.join("\n"), 0, 0));
			if (details.kind === "synth") {
				container.addChild(new Spacer(1));
				if (details.synthesis?.text?.trim()) {
					const preview = limitText(details.synthesis.text.trim(), 900);
					container.addChild(new Text(theme.fg("accent", theme.bold(`Convex Closeout Preview`)), 0, 0));
					container.addChild(new Text(preview, 0, 0));
					container.addChild(new Text(theme.fg("dim", "(expand with Ctrl+O for full details)"), 0, 0));
				} else {
					container.addChild(new Text(theme.fg("warning", "Convex closeout returned no visible text."), 0, 0));
				}
			}
			box.addChild(container);
			return box;
		}

		const mdTheme = getMarkdownTheme();
		if (details.analysis) {
			container.addChild(new Spacer(1));
			const judgeTags = [
				details.analysis.judgeRef ? `judge: ${details.analysis.judgeRef}${details.analysis.judgeDecorrelated === false ? " (correlated!)" : ""}` : undefined,
				details.analysis.taskShape ? `shape: ${details.analysis.taskShape}` : undefined,
				details.frameIds?.length ? `frames: ${details.frameIds.join(",")}` : undefined,
				details.phase && details.phase !== "single" ? `phase: ${details.phase}` : undefined,
			]
				.filter(Boolean)
				.join(" • ");
			if (judgeTags) container.addChild(new Text(theme.fg("dim", judgeTags), 0, 0));
			if (details.analysis.rubric?.must?.length) {
				container.addChild(new Text(`${theme.fg("success", theme.bold("Rubric must:"))} ${details.analysis.rubric.must.join(" · ")}`, 0, 0));
			}
			if (details.analysis.rubric?.mustNot?.length) {
				container.addChild(new Text(`${theme.fg("warning", theme.bold("Must not:"))} ${details.analysis.rubric.mustNot.join(" · ")}`, 0, 0));
			}
			if (details.analysis.rubric?.premiseCheck) {
				container.addChild(new Text(theme.fg("dim", `Premise: ${details.analysis.rubric.premiseCheck}`), 0, 0));
			}
			const tags = [
				details.analysis.recommendedRef ? `recommended: ${details.analysis.recommendedRef}` : undefined,
				details.analysis.actionableRef ? `actionable: ${details.analysis.actionableRef}` : undefined,
				details.analysis.cautiousRef ? `cautious: ${details.analysis.cautiousRef}` : undefined,
				details.analysis.creativeRef ? `creative: ${details.analysis.creativeRef}` : undefined,
				details.analysis.outlierRef ? `outlier: ${details.analysis.outlierRef}` : undefined,
			]
				.filter(Boolean)
				.join(" • ");
			if (tags) container.addChild(new Text(theme.fg("dim", tags), 0, 0));
			if (details.analysis.scores?.length) {
				container.addChild(new Text(theme.fg("dim", `scores: ${details.analysis.scores.map((entry) => `${entry.ref} ${entry.score}/10`).join(" • ")}`), 0, 0));
			}
			const behaviorObservations = details.analysis.behaviorObservations ?? [];
			if (behaviorObservations.length > 0) {
				container.addChild(new Text(theme.fg("warning", theme.bold("Behavior observations")), 0, 0));
				container.addChild(new Text(behaviorObservations.map((observation) => {
					const failures = observation.observed_failure_modes.map((mode) => `${mode.id}:${mode.severity}`).join(", ") || "none";
					return `- ${observation.model_or_agent}: visual ${observation.scores.visual_distinctiveness}/5, domain ${observation.scores.domain_fit}/5, scope ${observation.scores.frontend_scope_discipline}/5, no-backend ${observation.scores.avoids_backend_creep}/5, no-chat ${observation.scores.avoids_chat_session_language}/5; failures=${failures}`;
				}).join("\n"), 0, 0));
			}
			if (details.analysis.consensus.length > 0) {
				container.addChild(new Text(theme.fg("success", theme.bold("Consensus")), 0, 0));
				container.addChild(new Text(details.analysis.consensus.map((item) => `- ${item}`).join("\n"), 0, 0));
			}
			if (details.analysis.disagreements.length > 0) {
				container.addChild(new Text(theme.fg("warning", theme.bold("Disagreements")), 0, 0));
				container.addChild(new Text(details.analysis.disagreements.map((item) => `- ${item}`).join("\n"), 0, 0));
			}
			if (details.analysis.contradictions?.length) {
				container.addChild(new Text(theme.fg("error", theme.bold("Contradictions")), 0, 0));
				container.addChild(new Text(details.analysis.contradictions.map((item) => `- ${item}`).join("\n"), 0, 0));
			}
			if (details.analysis.recommendationReason) container.addChild(new Text(theme.fg("dim", `Why: ${details.analysis.recommendationReason}`), 0, 0));
		}

		container.addChild(new Spacer(1));
		for (const result of details.results) {
			const winnerMarker = details.winnerRef === result.ref ? ` ${theme.fg("success", "[winner]")}` : "";
			const usage = formatUsage(result.usage);
			const duration = formatDuration(result.durationMs);
			const meta = [usage, duration].filter(Boolean).join(" • ");
			container.addChild(new Text(`${theme.fg("accent", theme.bold(result.label))}${winnerMarker}${meta ? ` ${theme.fg("dim", meta)}` : ""}`, 0, 0));
			if (result.note) container.addChild(new Text(theme.fg("dim", result.note), 0, 0));
			if (result.errorMessage) container.addChild(new Text(theme.fg("error", result.errorMessage), 0, 0));
			else if (result.text.trim()) container.addChild(new Markdown(result.text.trim(), 0, 0, mdTheme));
			else container.addChild(new Text(theme.fg("dim", "(no output)"), 0, 0));
			container.addChild(new Spacer(1));
		}
		if (details.synthesis?.text) {
			container.addChild(new Text(theme.fg("accent", theme.bold(`Convex closeout · ${details.synthesis.modelLabel}`)), 0, 0));
			container.addChild(new Markdown(details.synthesis.text.trim(), 0, 0, mdTheme));
		}

		box.addChild(container);
		return box;
	});

	const showCompareDoctor = async (ctx: ExtensionContext) => {
		const config = readCompareConfig(ctx.cwd);
		const options = buildModelOptions(ctx);
		const defaultRefs = chooseDefaultRefs(ctx, options, runtimeState, config);
		const localGatewayHealth = await checkLocalGateway(1000);
		const lines: string[] = [];
		lines.push("Compare doctor");
		lines.push(`${localGatewayHealth.ok ? "ok" : "skip"} local-gateway gateway ${localGatewayHealthUrl()}${localGatewayHealth.detail ? ` (${localGatewayHealth.detail})` : ""}`);
		for (const ref of defaultRefs) {
			const option = options.find((item) => item.ref === ref);
			if (!option) {
				lines.push(`skip ${ref} not found`);
				continue;
			}
			if (isLocalGatewayModel(option.model)) {
				const modelRoutable = localGatewayHealth.ok && (!localGatewayHealth.routableModelIds || localGatewayHealth.routableModelIds.has(option.model.id));
				lines.push(`${modelRoutable ? "ok" : "skip"} ${ref} ${modelRoutable ? "gateway routable" : "gateway model unavailable"}`);
				continue;
			}
			if (isClaudeCliProviderModel(option.model) || (getAnthropicCompareRoute(runtimeState) === "cli" && mapAnthropicCompareRefToClaudeCli(option.ref))) {
				lines.push(`ok ${ref} local/CLI routable`);
				continue;
			}
			const auth = await ctx.modelRegistry.getApiKeyAndHeaders(option.model);
			lines.push(`${auth.ok ? "ok" : "skip"} ${ref} ${auth.ok ? "auth configured" : "auth unavailable"}`);
		}
		if (defaultRefs.length === 0) lines.push("skip no default compare refs are runnable");
		ctx.ui.notify(lines.join("\n"), localGatewayHealth.ok ? "success" : "warning");
	};

	pi.registerCommand("compare-doctor", {
		description: "Diagnose compare model availability, including Local Gateway gateway lanes",
		handler: async (_args, ctx) => {
			await showCompareDoctor(ctx);
		},
	});

	pi.registerCommand("cmp-doctor", {
		description: "Alias for /compare-doctor",
		handler: async (_args, ctx) => {
			await showCompareDoctor(ctx);
		},
	});

	const showCompareCards = (args: string, ctx: ExtensionContext) => {
		const cards = loadAgentCards();
		const query = args.trim().toLowerCase();
		const selected = Object.values(cards)
			.filter((card): card is AgentCard => isObjectRecord(card) && typeof card.id === "string")
			.filter((card) => !query || card.id.toLowerCase().includes(query))
			.sort((a, b) => b.sample_count - a.sample_count)
			.slice(0, 8);
		if (selected.length === 0) {
			ctx.ui.notify(query ? `No compare behavior cards matched: ${query}` : "No compare behavior cards recorded yet", "info");
			return;
		}
		ctx.ui.notify([
			"Compare behavior cards",
			`store: ${COMPARE_AGENT_CARDS_FILE}`,
			...selected.map(formatAgentCardForDisplay),
		].join("\n\n"), "info");
	};

	pi.registerCommand("compare-cards", {
		description: "Show rolled-up compare behavior cards, optionally filtered by model/ref",
		handler: async (args, ctx) => {
			showCompareCards(args, ctx);
		},
	});

	pi.registerCommand("cmp-cards", {
		description: "Alias for /compare-cards",
		handler: async (args, ctx) => {
			showCompareCards(args, ctx);
		},
	});

	pi.registerTool({
		name: "convex_compare",
		label: "Convex Compare",
		description: "ToolBroker compare lane: run Pi's convex multi-model compare with a model-decided deadline, prune stuck lanes, and return the automatic closeout.",
		promptSnippet: "convex_compare: run multi-model convex compare as a tool; model-decided timeout; auto pick/prune/graft closeout.",
		promptGuidelines: [
			"Use convex_compare when the user wants model comparison, a second-opinion tournament, or an automatic convex closeout; do not type or suggest slash commands for the agent to invoke.",
			"convex_compare is one pass only: no sketch tier, no pre-pass, no survivor phase.",
			"convex_compare returns a closeout plus failed/pruned lane gaps; answer from that tool result instead of averaging candidates.",
		],
		parameters: Type.Object({
			prompt: Type.String({ description: "The exact prompt/question/task to compare across models." }),
			preset: Type.Optional(Type.String({ description: "Optional compare preset name from compare-models.json." })),
			refs: Type.Optional(Type.Array(Type.String(), { description: "Optional explicit model refs. Defaults to configured compare lanes." })),
			scope: Type.Optional(StringEnum(["full", "recent5", "recent3", "recent1", "prompt"] as const)),
			frames: Type.Optional(Type.Array(Type.String(), { description: "Optional frame ids from compare-models.json." })),
			timeout: Type.Optional(Type.String({ description: "Optional manual override: auto, off, 5m, 90s, etc. Omit or use auto to let the planner model decide." })),
		}),
		async execute(_toolCallId, params, signal, onUpdate, ctx) {
			const config = readCompareConfig(ctx.cwd);
			const prompt = params.prompt.trim();
			if (!prompt) throw new Error("convex_compare requires a non-empty prompt");
			const timeoutOverride = params.timeout === undefined ? undefined : parseDurationMs(params.timeout);
			if (params.timeout !== undefined && timeoutOverride === undefined && !["auto", "on", "true", "yes"].includes(params.timeout.trim().toLowerCase())) {
				throw new Error(`Invalid timeout override: ${params.timeout}`);
			}

			const allOptions = buildModelOptions(ctx);
			if (allOptions.length === 0) throw new Error("No compare models are available");
			const state = runtimeState;
			const selectedRefs = params.refs?.length
				? params.refs.slice(0, MAX_SELECTED_MODELS)
				: params.preset
					? (choosePresetRefs(ctx, allOptions, state, config, params.preset) ?? [])
					: chooseDefaultRefs(ctx, allOptions, state, config);
			if (params.preset && selectedRefs.length === 0) throw new Error(`Compare preset is unavailable or empty: ${params.preset}`);
			const rawSelectedOptions = selectedRefs
				.map((ref) => allOptions.find((option) => option.ref === ref))
				.filter((option): option is CompareModelOption => Boolean(option));
			if (rawSelectedOptions.length === 0) throw new Error("No selected compare refs matched available models");
			const runnablePreflight = rawSelectedOptions.filter((option) => isRunnableCompareOption(ctx, option, state));
			const { runnable: preflightOptions, skipped } = await preflightSelectedCompareOptions(ctx, runnablePreflight, state);
			if (preflightOptions.length === 0) {
				throw new Error(`No selected compare lanes are authenticated/routable${skipped.length ? `; skipped ${skipped.map((option) => option.ref).join(", ")}` : ""}`);
			}

			const requestedScope = params.scope ? parseScopeName(params.scope) ?? DEFAULT_SCOPE : state.defaultScope ?? config.defaultScope ?? DEFAULT_SCOPE;
			const routedOptions = maybeRouteSelectedOptionsThroughClaudeCli(pi, ctx, preflightOptions, getAnthropicCompareRoute(state));
			const frameLibrary = config.frames ?? {};
			const frames = (params.frames ?? [])
				.map((id) => (frameLibrary[id] ? { id, brief: frameLibrary[id] } : undefined))
				.filter((frame): frame is CompareFrame => Boolean(frame));
			let compareOptions = expandOptionsWithFrames(routedOptions, frames, prompt);
			if (compareOptions.length === 0) throw new Error("No compare lanes remained after frame expansion");

			const runId = `${Date.now()}-${Math.random().toString(36).slice(2, 8)}`;
			persistState(ctx, {
				lastRoutedPrompt: prompt,
				lastCanceledPrompt: undefined,
				lastSelectedRefs: preflightOptions.map((option) => option.ref),
				promptHistory: recordPromptHistoryEntry(runtimeState.promptHistory ?? [], prompt, "routed"),
			});

			onUpdate?.({ content: [{ type: "text", text: "convex_compare: asking planner model for deadline..." }] });
			const timeoutDecision = await resolveCompareTimeoutDecision(ctx, config, prompt, compareOptions, requestedScope, timeoutOverride);
			appendCompareTrace({
				type: "compare-tool-timeout-decision",
				runId,
				timestamp: Date.now(),
				source: timeoutDecision.source,
				plannerRef: timeoutDecision.plannerRef,
				timeoutMs: timeoutDecision.timeoutMs,
				rationale: timeoutDecision.rationale,
				promptPreview: buildPromptPreview(prompt),
			});
			onUpdate?.({
				content: [{ type: "text", text: `convex_compare: running ${compareOptions.length} lane(s), deadline ${timeoutDecision.timeoutMs ? formatDurationHuman(timeoutDecision.timeoutMs) : "off"} (${timeoutDecision.source})...` }],
				details: { runId, timeoutDecision },
			});
			const flow = await runComparePromptHeadless(
				ctx,
				prompt,
				compareOptions,
				requestedScope,
				config,
				runId,
				timeoutDecision.timeoutMs,
				signal,
				(message) => onUpdate?.({ content: [{ type: "text", text: `convex_compare: ${message}` }] }),
			);
			const successfulResults = flow.results.filter((result) => result.status === "done" && result.text.trim());
			const winnerRef = (() => {
				const validRefs = new Set(flow.results.map((result) => result.ref));
				if (flow.analysis?.recommendedRef && validRefs.has(flow.analysis.recommendedRef)) return flow.analysis.recommendedRef;
				const scored = [...(flow.analysis?.scores ?? [])].filter((entry) => validRefs.has(entry.ref)).sort((a, b) => b.score - a.score)[0];
				return scored?.ref ?? successfulResults[0]?.ref ?? flow.results[0]?.ref;
			})();
			const synthesis = successfulResults.length > 0
				? await synthesizeResultsHeadless(ctx, prompt, flow.results, compareOptions, flow.analysis, runtimeState.preferredSynthesisRef, config, signal)
				: null;
			const details: CompareArtifactDetails = {
				kind: synthesis ? "synth" : "partial",
				prompt,
				timestamp: Date.now(),
				requestedScope,
				results: flow.results,
				analysis: flow.analysis,
				winnerRef,
				frameIds: frames.map((frame) => frame.id),
				phase: "single",
				synthesis: synthesis ?? undefined,
			};
			appendCompareLedger({
				schemaVersion: COMPARE_LEDGER_SCHEMA_VERSION,
				kind: "compare_tool",
				runId,
				ts: new Date().toISOString(),
				sessionId: ctx.sessionManager.getSessionId(),
				cwd: ctx.cwd,
				promptPreview: buildPromptPreview(prompt),
				scope: requestedScope,
				phase: "single",
				frames: details.frameIds ?? [],
				timeoutMs: timeoutDecision.timeoutMs,
				timeoutSource: timeoutDecision.source,
				timedOut: flow.timedOut,
				lanes: flow.results.map((result) => ({ ref: result.ref, servedByRef: result.servedByRef ?? null, status: result.status, durationMs: result.durationMs ?? null, failure: classifyCompareFailure(result) ?? null })),
				judge: flow.analysis ? { ref: flow.analysis.judgeRef ?? null, recommendedRef: flow.analysis.recommendedRef ?? null, recommendationReason: flow.analysis.recommendationReason ?? null } : null,
				synth: synthesis ? { modelRef: synthesis.modelRef, durationMs: synthesis.durationMs ?? null, textChars: synthesis.text.length } : null,
				outcome: successfulResults.length > 0 ? "applied" : "no-successful-lanes",
			});
			const text = buildCompareToolText(details, timeoutDecision, flow.timedOut);
			return {
				content: [{ type: "text", text }],
				details: {
					runId,
					timeoutDecision,
					timedOut: flow.timedOut,
					winnerRef,
					results: flow.results.map((result) => ({ ref: result.ref, status: result.status, failure: classifyCompareFailure(result) ?? null, durationMs: result.durationMs ?? null })),
				},
			};
		},
	});

	const buildCompareCompletions = (prefix: string) => {
		const config = readCompareConfig(process.cwd());
		const presets = Object.keys(config.presets ?? {});
		const frameNames = Object.keys(config.frames ?? {});
		const framePresetNames = Object.keys(config.framePresets ?? {});
		const items = [
			...presets.flatMap((name) => [
				{ value: `preset:${name}`, label: `preset:${name}` },
				{ value: `@${name}`, label: `@${name}` },
			]),
			...(["full", "recent5", "recent3", "recent1", "prompt"] as const).map((name) => ({ value: `scope:${name}`, label: `scope:${name}` })),
			...framePresetNames.map((name) => ({ value: `frames:${name}`, label: `frames:${name}` })),
			...frameNames.map((name) => ({ value: `frames:${name}`, label: `frames:${name}` })),
			...(frameNames.length > 0 ? [{ value: "frames:all", label: "frames:all" }] : []),
			{ value: "closeout:convex", label: "closeout:convex (auto pick/prune/graft)" },
			{ value: "closeout:manual", label: "closeout:manual (show result menu)" },
			{ value: "timeout:auto", label: "timeout:auto (model-decided deadline)" },
			{ value: "timeout:off", label: "timeout:off (wait indefinitely)" },
			{ value: "timeout:5m", label: "timeout:5m" },
		];
		const filtered = items.filter((item) => item.value.startsWith(prefix));
		return filtered.length > 0 ? filtered : null;
	};

	pi.registerCommand("compare-models", {
		description: "Alias for /cmp with picker support (preset:<name>, @name, scope:<name>, frames:<ids|preset|all>, closeout:manual|convex, timeout:<auto|off|5m>)",
		getArgumentCompletions: buildCompareCompletions,
		handler: async (args, ctx) => {
			const parsed = parseCompareCommandArgs(args, readCompareConfig(ctx.cwd));
			await startCompareFlow(pi, ctx, runtimeState, {
				promptOverride: parsed.promptOverride,
				presetName: parsed.presetName,
				scopeOverride: parsed.scopeOverride,
				frameIds: parsed.frameIds,
				autoCloseout: parsed.autoCloseout,
				timeoutMs: parsed.timeoutMs,
				skipSelector: Boolean(parsed.presetName),
				skipScopeSelector: Boolean(parsed.scopeOverride),
				onSelectionRemember: (patch) => persistState(ctx, patch),
			});
		},
	});

	pi.registerCommand("compare", {
		description: "Alias for /compare-models",
		getArgumentCompletions: buildCompareCompletions,
		handler: async (args, ctx) => {
			const parsed = parseCompareCommandArgs(args, readCompareConfig(ctx.cwd));
			await startCompareFlow(pi, ctx, runtimeState, {
				promptOverride: parsed.promptOverride,
				presetName: parsed.presetName,
				scopeOverride: parsed.scopeOverride,
				frameIds: parsed.frameIds,
				autoCloseout: parsed.autoCloseout,
				timeoutMs: parsed.timeoutMs,
				skipSelector: Boolean(parsed.presetName),
				skipScopeSelector: Boolean(parsed.scopeOverride),
				onSelectionRemember: (patch) => persistState(ctx, patch),
			});
		},
	});

	pi.registerCommand("cmp", {
		description: "Convex multi-model compare: auto-runs lanes, model-decides deadline, prunes stuck lanes, and closes out (supports frames:, closeout:manual|convex, timeout:<auto|off|5m>)",
		getArgumentCompletions: buildCompareCompletions,
		handler: async (args, ctx) => {
			if (args.trim().toLowerCase() === "doctor") {
				await showCompareDoctor(ctx);
				return;
			}
			const parsed = parseCompareCommandArgs(args, readCompareConfig(ctx.cwd));
			await startCompareFlow(pi, ctx, runtimeState, {
				promptOverride: parsed.promptOverride,
				presetName: parsed.presetName,
				scopeOverride: parsed.scopeOverride ?? runtimeState.defaultScope,
				frameIds: parsed.frameIds,
				autoCloseout: parsed.autoCloseout,
				timeoutMs: parsed.timeoutMs,
				skipSelector: true,
				skipScopeSelector: true,
				onSelectionRemember: (patch) => persistState(ctx, patch),
			});
		},
	});

	pi.registerCommand("compare-calibration", {
		description: "Toggle calibration mode: hide the judge verdict until you pick, and log judge-vs-human agreement",
		getArgumentCompletions: (prefix) => {
			const items = ["on", "off", "toggle"].map((value) => ({ value, label: value }));
			const filtered = items.filter((item) => item.value.startsWith(prefix));
			return filtered.length > 0 ? filtered : null;
		},
		handler: async (args, ctx) => {
			const normalized = args.trim().toLowerCase();
			const next =
				normalized === "on" ? true : normalized === "off" ? false : !runtimeState.calibrationMode;
			persistState(ctx, { calibrationMode: next });
			ctx.ui.notify(
				next
					? "Calibration mode on: judge verdicts hidden until you pick; agreement logged to the compare ledger"
					: "Calibration mode off: judge verdicts shown immediately",
				next ? "success" : "info",
			);
		},
	});

	pi.registerCommand("compare-closeout", {
		description: "Set or inspect compare closeout mode: automatic pick/prune/graft closeout or manual result menu",
		getArgumentCompletions: (prefix) => {
			const items = ["convex", "manual", "off", "toggle"].map((value) => ({ value, label: value }));
			const filtered = items.filter((item) => item.value.startsWith(prefix));
			return filtered.length > 0 ? filtered : null;
		},
		handler: async (args, ctx) => {
			const normalized = args.trim().toLowerCase();
			if (!normalized) {
				ctx.ui.notify(`Compare closeout: ${autoCloseoutLabel(runtimeState.autoCloseout)}`, "info");
				return;
			}
			const next = normalized === "toggle"
				? (runtimeState.autoCloseout === "convex" ? "off" : "convex")
				: normalizeAutoCloseoutMode(normalized);
			if (!next) {
				ctx.ui.notify("Unknown closeout mode. Use convex, manual/off, or toggle", "warning");
				return;
			}
			persistState(ctx, { autoCloseout: next });
			ctx.ui.notify(next === "convex" ? "Compare closeout set to automatic pick/prune/graft" : "Compare closeout set to manual result menu", next === "convex" ? "success" : "info");
		},
	});

	pi.registerCommand("compare-preset", {
		description: "Run compare with a named preset: /compare-preset <name> [prompt]",
		getArgumentCompletions: (prefix) => {
			const config = readCompareConfig(process.cwd());
			const presets = Object.keys(config.presets ?? {}).map((name) => ({ value: name, label: name }));
			const filtered = presets.filter((item) => item.value.startsWith(prefix));
			return filtered.length > 0 ? filtered : null;
		},
		handler: async (args, ctx) => {
			const trimmed = args.trim();
			const config = readCompareConfig(ctx.cwd);
			if (!trimmed) {
				const presetName = await showPresetSelector(ctx, config);
				if (!presetName) return;
				await startCompareFlow(pi, ctx, runtimeState, { presetName, skipSelector: true, onSelectionRemember: (patch) => persistState(ctx, patch) });
				return;
			}
			const firstSpace = trimmed.search(/\s/);
			const presetName = firstSpace === -1 ? trimmed : trimmed.slice(0, firstSpace);
			const promptOverride = firstSpace === -1 ? undefined : trimmed.slice(firstSpace).trim() || undefined;
			await startCompareFlow(pi, ctx, runtimeState, { promptOverride, presetName, skipSelector: true, onSelectionRemember: (patch) => persistState(ctx, patch) });
		},
	});

	pi.registerCommand("compare-scope", {
		description: "Set or inspect the default compare scope",
		getArgumentCompletions: (prefix) => {
			const items = ["full", "recent5", "recent3", "recent1", "prompt"].map((value) => ({ value, label: value }));
			const filtered = items.filter((item) => item.value.startsWith(prefix));
			return filtered.length > 0 ? filtered : null;
		},
		handler: async (args, ctx) => {
			const parsed = parseScopeName(args.trim());
			if (parsed) {
				persistState(ctx, { defaultScope: parsed });
				ctx.ui.notify(`Default compare scope set to ${scopeLabel(parsed)}`, "success");
				return;
			}
			if (args.trim()) {
				ctx.ui.notify("Unknown scope. Use full, recent5, recent3, recent1, or prompt", "warning");
				return;
			}
			const nextScope = await showScopeSelector(ctx, runtimeState.defaultScope ?? DEFAULT_SCOPE);
			if (!nextScope) return;
			persistState(ctx, { defaultScope: nextScope });
			ctx.ui.notify(`Default compare scope set to ${scopeLabel(nextScope)}`, "success");
		},
	});


	pi.registerCommand("compare-route", {
		description: "Set or inspect how Anthropic/Fable compare lanes run: Claude Code subscription CLI or direct API/gateway",
		getArgumentCompletions: (prefix) => {
			const items = ["api", "extra", "cli", "toggle"].map((value) => ({ value, label: value }));
			const filtered = items.filter((item) => item.value.startsWith(prefix));
			return filtered.length > 0 ? filtered : null;
		},
		handler: async (args, ctx) => {
			const normalized = args.trim().toLowerCase();
			if (!normalized) {
				ctx.ui.notify(`Anthropic compare route: ${anthropicCompareRouteLabel(getAnthropicCompareRoute(runtimeState))}`, "info");
				return;
			}
			if (normalized === "toggle") {
				const nextRoute = getAnthropicCompareRoute(runtimeState) === "cli" ? "extra" : "cli";
				setAnthropicRoute(ctx, nextRoute);
				return;
			}
			if (normalized === "cli") {
				setAnthropicRoute(ctx, "cli");
				return;
			}
			if (normalized === "api" || normalized === "extra") {
				setAnthropicRoute(ctx, "extra");
				return;
			}
			ctx.ui.notify("Unknown route. Use api, extra, cli, or toggle", "warning");
		},
	});

	pi.registerCommand("compare-cli", {
		description: "Route Anthropic/Fable compare lanes through the local Claude Code subscription harness",
		handler: async (_args, ctx) => {
			setAnthropicRoute(ctx, "cli");
		},
	});

	pi.registerCommand("compare-extra", {
		description: "Route Anthropic compare lanes through the direct Anthropic API",
		handler: async (_args, ctx) => {
			setAnthropicRoute(ctx, "extra");
		},
	});

	pi.registerCommand("compare-api", {
		description: "Route Anthropic compare lanes through the direct Anthropic API",
		handler: async (_args, ctx) => {
			setAnthropicRoute(ctx, "extra");
		},
	});

	pi.registerCommand("compare-on", {
		description: "Enable sticky compare mode for normal prompts",
		handler: async (_args, ctx) => {
			persistState(ctx, { stickyMode: true });
			ctx.ui.notify("Sticky compare mode enabled", "success");
		},
	});

	pi.registerCommand("compare-off", {
		description: "Disable sticky compare mode",
		handler: async (_args, ctx) => {
			persistState(ctx, { stickyMode: false });
			ctx.ui.notify("Sticky compare mode disabled", "info");
		},
	});

	pi.registerCommand("compare-toggle", {
		description: "Toggle sticky compare mode",
		handler: async (_args, ctx) => {
			persistState(ctx, { stickyMode: !runtimeState.stickyMode });
			ctx.ui.notify(runtimeState.stickyMode ? "Sticky compare mode enabled" : "Sticky compare mode disabled", runtimeState.stickyMode ? "success" : "info");
		},
	});

	pi.registerCommand("compare-last-prompt", {
		description: "Restore the last routed or canceled compare prompt into the editor",
		handler: async (_args, ctx) => {
			restoreRememberedPrompt(ctx);
		},
	});

	pi.registerCommand("cmp-last", {
		description: "Alias for /compare-last-prompt",
		handler: async (_args, ctx) => {
			restoreRememberedPrompt(ctx);
		},
	});

	pi.registerCommand("compare-history", {
		description: "Choose from remembered compare prompts and restore one into the editor",
		handler: async (_args, ctx) => {
			await restorePromptFromHistory(ctx);
		},
	});

	pi.registerCommand("cmp-history", {
		description: "Alias for /compare-history",
		handler: async (_args, ctx) => {
			await restorePromptFromHistory(ctx);
		},
	});

	const quickCompare = async (ctx: ExtensionContext, promptOverride: string) => {
		await startCompareFlow(pi, ctx, runtimeState, {
			promptOverride,
			scopeOverride: runtimeState.defaultScope,
			skipSelector: true,
			skipScopeSelector: true,
			onSelectionRemember: (patch) => persistState(ctx, patch),
		});
	};

	pi.registerShortcut(Key.ctrlShift("m"), {
		description: "Quick compare using your default/last-selected model set",
		handler: async (ctx) => {
			await quickCompare(ctx, ctx.ui.getEditorText());
		},
	});

	pi.registerShortcut("alt+m", {
		description: "Quick compare using your default/last-selected model set",
		handler: async (ctx) => {
			await quickCompare(ctx, ctx.ui.getEditorText());
		},
	});

	pi.registerShortcut("f6", {
		description: "Quick compare using your default/last-selected model set",
		handler: async (ctx) => {
			await quickCompare(ctx, ctx.ui.getEditorText());
		},
	});

	pi.on("input", async (event, ctx) => {
		if (!runtimeState.stickyMode) return { action: "continue" as const };
		if (event.source === "extension") return { action: "continue" as const };
		const text = event.text.trim();
		if (!text || text.startsWith("/")) return { action: "continue" as const };
		if (event.images && event.images.length > 0) {
			ctx.ui.notify("Sticky compare mode does not support images yet", "warning");
			return { action: "handled" as const };
		}
		await quickCompare(ctx, text);
		return { action: "handled" as const };
	});

	pi.on("session_start", async (_event, ctx) => {
		restoreState(ctx);
		if (pi.getFlag(CLAUDE_CLI_COMPARE_FLAG) === true && getAnthropicCompareRoute(runtimeState) !== "cli") {
			if (ensureCliRouteAvailable(ctx)) {
				persistState(ctx, { anthropicRoute: "cli", anthropicRoutePreferenceVersion: ANTHROPIC_COMPARE_ROUTE_PREF_VERSION });
			}
		}
	});
	pi.on("session_tree", async (_event, ctx) => {
		restoreState(ctx);
	});
	pi.on("session_fork", async (_event, ctx) => {
		restoreState(ctx);
	});
}
