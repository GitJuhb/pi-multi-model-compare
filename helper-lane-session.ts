import { sep } from "node:path";
import type { AgentMessage } from "@mariozechner/pi-agent-core";
import type { AssistantMessage, Model } from "@mariozechner/pi-ai";
import {
	createAgentSession,
	DefaultResourceLoader,
	getAgentDir,
	SessionManager,
	type ExtensionContext,
} from "@mariozechner/pi-coding-agent";

export interface HelperCompareLaneUpdate {
	text?: string;
	thinking?: string;
	note?: string;
	requestSentAt?: number;
	firstEventAt?: number;
	firstTokenAt?: number;
}

export interface HelperCompareLaneResult {
	text: string;
	thinking?: string;
	stopReason?: AssistantMessage["stopReason"];
	errorMessage?: string;
	usage?: AssistantMessage["usage"];
	status: "done" | "error" | "aborted";
	requestSentAt?: number;
	firstEventAt?: number;
	firstTokenAt?: number;
	preflightWarnings: string[];
	usedToolNames: string[];
	usedFileEvidence: boolean;
	usedWebEvidence: boolean;
	recentToolActivity: string[];
}

export interface HelperCompareLaneParams {
	ctx: ExtensionContext;
	model: Model<any>;
	prompt: string;
	baseMessages: AgentMessage[];
	signal: AbortSignal;
	onUpdate?: (update: HelperCompareLaneUpdate) => void;
}

const COMPARE_LANE_APPEND_SYSTEM_PROMPT = [
	"You are participating in Pi's multi-model compare mode.",
	"This lane is read-only and intentionally narrow.",
	"You may inspect local files using the read tool only.",
	"If the prompt names a concrete file path, read that path directly before answering.",
	"Use at most three read calls; if more evidence is needed, state the gap instead of broadening discovery.",
	"Do not modify files, do not write patches, do not run shell commands, and do not perform repo-wide discovery.",
	"Compare lanes are not exhaustive audit agents; produce a compact evidence-backed opinion for the parent synthesis.",
	"When citing local evidence, mention compact file paths.",
	"Answer the current prompt directly and concisely.",
].join("\n");

const COMPARE_LANE_ALLOWED_TOOLS = ["read"] as const;
const COMPARE_HELPER_EXCLUDED_EXTENSION_DIRS = [
	"multi-model-compare",
] as const;

function isCompareHelperExcludedExtensionPath(resolvedPath: string): boolean {
	return COMPARE_HELPER_EXCLUDED_EXTENSION_DIRS.some((dirName) =>
		resolvedPath.includes(`${sep}${dirName}${sep}`),
	);
}

async function ignoreSessionCleanupError(cleanup: () => unknown): Promise<void> {
	try {
		await Promise.resolve(cleanup());
	} catch {
		// Compare lane cleanup should never replace the lane result.
	}
}

function extractTextFromAssistantMessage(message: AgentMessage | undefined): string {
	if (!message || (message as { role?: string }).role !== "assistant") return "";
	const content = (message as { content?: unknown }).content;
	if (!Array.isArray(content)) return "";
	return content
		.map((part) => {
			if (!part || typeof part !== "object") return "";
			const candidate = part as Record<string, unknown>;
			if (candidate.type === "text" && typeof candidate.text === "string") return candidate.text;
			return "";
		})
		.filter(Boolean)
		.join("\n")
		.trim();
}

function extractThinkingFromAssistantMessage(message: AgentMessage | undefined): string | undefined {
	if (!message || (message as { role?: string }).role !== "assistant") return undefined;
	const content = (message as { content?: unknown }).content;
	if (!Array.isArray(content)) return undefined;
	const thinking = content
		.map((part) => {
			if (!part || typeof part !== "object") return "";
			const candidate = part as Record<string, unknown>;
			if (candidate.type === "thinking" && typeof candidate.thinking === "string") return candidate.thinking;
			return "";
		})
		.filter(Boolean)
		.join("\n")
		.trim();
	return thinking || undefined;
}

function getLastAssistantMessage(messages: AgentMessage[]): AgentMessage | undefined {
	for (let i = messages.length - 1; i >= 0; i--) {
		const message = messages[i];
		if ((message as { role?: string }).role === "assistant") return message;
	}
	return undefined;
}

export async function runCompareLaneWithHelperSession(params: HelperCompareLaneParams): Promise<HelperCompareLaneResult> {
	const { ctx, model, prompt, baseMessages, signal, onUpdate } = params;
	const preflightWarnings: string[] = [];
	const usedToolNames = new Set<string>();
	const recentToolActivity: string[] = [];
	let requestSentAt: number | undefined;
	let firstEventAt: number | undefined;
	let firstTokenAt: number | undefined;
	let streamedText = "";
	let streamedThinking = "";

	const loader = new DefaultResourceLoader({
		cwd: ctx.cwd,
		agentDir: getAgentDir(),
		noSkills: true,
		noPromptTemplates: true,
		noThemes: true,
		appendSystemPromptOverride: (base) => [...base, COMPARE_LANE_APPEND_SYSTEM_PROMPT],
		extensionsOverride: (base) => ({
			...base,
			extensions: base.extensions.filter((extension) => !isCompareHelperExcludedExtensionPath(extension.resolvedPath)),
		}),
	});
	await loader.reload();

	const { session } = await createAgentSession({
		cwd: ctx.cwd,
		model,
		modelRegistry: ctx.modelRegistry,
		resourceLoader: loader,
		sessionManager: SessionManager.inMemory(ctx.cwd),
		tools: [...COMPARE_LANE_ALLOWED_TOOLS],
	});
	await session.bindExtensions({});

	const abortHelperSession = () => {
		void ignoreSessionCleanupError(() => session.abort());
	};
	if (signal.aborted) abortHelperSession();
	else signal.addEventListener("abort", abortHelperSession, { once: true });

	try {
		session.agent.state.messages = baseMessages;

		const availableToolNames = new Set(session.getAllTools().map((tool) => tool.name));
		const activeToolNames = COMPARE_LANE_ALLOWED_TOOLS.filter((toolName) => availableToolNames.has(toolName));

		if (!availableToolNames.has("read")) {
			throw new Error("Compare helper lane requires the read tool, but it was not available");
		}
		if (activeToolNames.length === 0) {
			throw new Error("Compare helper lane could not activate any allowed tools");
		}

		session.setActiveToolsByName(activeToolNames);
		onUpdate?.({
			note: [
				"helper-session",
				`tools:${activeToolNames.join(",")}`,
				preflightWarnings.length > 0 ? preflightWarnings.join(" • ") : undefined,
			]
				.filter(Boolean)
				.join(" • "),
		});

		session.subscribe((event) => {
			const rememberTool = (toolName: string, phase: string) => {
				usedToolNames.add(toolName);
				recentToolActivity.push(`${phase}:${toolName}`);
				while (recentToolActivity.length > 6) recentToolActivity.shift();
			};
			if (!firstEventAt && event.type !== "queue_update") {
				firstEventAt = Date.now();
				onUpdate?.({ firstEventAt });
			}

			if (event.type === "message_update") {
				const assistantEvent = event.assistantMessageEvent;
				if (assistantEvent.type === "text_delta") {
					streamedText += assistantEvent.delta;
					if (!firstTokenAt) {
						firstTokenAt = Date.now();
					}
					onUpdate?.({ text: streamedText, thinking: streamedThinking, firstTokenAt });
					return;
				}
				if (assistantEvent.type === "thinking_delta") {
					streamedThinking += assistantEvent.delta;
					onUpdate?.({ text: streamedText, thinking: streamedThinking });
					return;
				}
				return;
			}

			if (event.type === "tool_execution_start") {
				rememberTool(event.toolName, "start");
				onUpdate?.({ note: `tool:${event.toolName}` });
				return;
			}

			if (event.type === "tool_execution_end") {
				rememberTool(event.toolName, event.isError ? "error" : "done");
				onUpdate?.({ note: event.isError ? `tool-error:${event.toolName}` : `tool-done:${event.toolName}` });
			}
		});

		requestSentAt = Date.now();
		onUpdate?.({ requestSentAt, note: "helper-session • request-sent" });
		await session.prompt(prompt, {
			expandPromptTemplates: false,
			source: "extension",
		});

		const finalAssistant = getLastAssistantMessage(session.messages) as AssistantMessage | undefined;
		const stopReason = finalAssistant?.stopReason;
		const errorMessage = finalAssistant?.errorMessage;
		const usedToolList = Array.from(usedToolNames.values());
		return {
			text: extractTextFromAssistantMessage(finalAssistant) || streamedText,
			thinking: extractThinkingFromAssistantMessage(finalAssistant) || streamedThinking || undefined,
			stopReason,
			errorMessage,
			usage: finalAssistant?.usage,
			status: errorMessage ? "error" : stopReason === "aborted" ? "aborted" : stopReason === "error" ? "error" : "done",
			requestSentAt,
			firstEventAt,
			firstTokenAt,
			preflightWarnings,
			usedToolNames: usedToolList,
			usedFileEvidence: usedToolList.some((toolName) => ["read", "grep", "find", "ls"].includes(toolName)),
			usedWebEvidence: usedToolList.includes("mcp"),
			recentToolActivity: [...recentToolActivity],
		};
	} catch (error) {
		const usedToolList = Array.from(usedToolNames.values());
		const errorMessage = error instanceof Error ? error.message : String(error);
		return {
			text: streamedText,
			thinking: streamedThinking || undefined,
			status: signal.aborted ? "aborted" : "error",
			errorMessage,
			requestSentAt,
			firstEventAt,
			firstTokenAt,
			preflightWarnings,
			usedToolNames: usedToolList,
			usedFileEvidence: usedToolList.some((toolName) => ["read", "grep", "find", "ls"].includes(toolName)),
			usedWebEvidence: usedToolList.includes("mcp"),
			recentToolActivity: [...recentToolActivity],
		};
	} finally {
		signal.removeEventListener("abort", abortHelperSession);
		await ignoreSessionCleanupError(() => session.dispose());
	}
}
