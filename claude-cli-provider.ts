import { spawn, spawnSync } from "node:child_process";
import type { ExtensionAPI } from "@mariozechner/pi-coding-agent";
import {
	calculateCost,
	createAssistantMessageEventStream,
	type Api,
	type AssistantMessage,
	type AssistantMessageEventStream,
	type Context,
	type Model,
	type SimpleStreamOptions,
} from "@mariozechner/pi-ai";

export interface ClaudeCliCompareModel extends Model<Api> {
	provider: typeof CLAUDE_CLI_PROVIDER;
	id: "fable";
}

export const CLAUDE_CLI_COMPARE_FLAG = "compare-claude-cli";
export const CLAUDE_CLI_PROVIDER = "claude-cli";

const CLAUDE_CLI_MODEL = "fable";
const CLAUDE_CLI_ROUTE_NOTE = "via local Claude Code subscription (`claude -p --model fable`) • read-only • file+web tools";
const CLAUDE_CLI_ALLOWED_TOOLS = "Read,Grep,Glob,LS,WebSearch,WebFetch";

interface ClaudeCliAvailability {
	ok: boolean;
	reason?: string;
	version?: string;
}

let cachedAvailability: ClaudeCliAvailability | undefined;
let providerRegistered = false;

function detectClaudeCliAvailability(): ClaudeCliAvailability {
	if (cachedAvailability) return cachedAvailability;
	try {
		const result = spawnSync("claude", ["--version"], {
			encoding: "utf8",
			stdio: ["ignore", "pipe", "pipe"],
		});
		if (result.error) {
			cachedAvailability = {
				ok: false,
				reason: result.error.message,
			};
			return cachedAvailability;
		}
		if (result.status !== 0) {
			cachedAvailability = {
				ok: false,
				reason: result.stderr?.trim() || `claude --version exited with ${result.status}`,
			};
			return cachedAvailability;
		}
		cachedAvailability = {
			ok: true,
			version: result.stdout?.trim() || undefined,
		};
		return cachedAvailability;
	} catch (error) {
		cachedAvailability = {
			ok: false,
			reason: error instanceof Error ? error.message : String(error),
		};
		return cachedAvailability;
	}
}

export function getClaudeCliAvailability(): ClaudeCliAvailability {
	return detectClaudeCliAvailability();
}

export function getClaudeCliRouteNote(): string {
	return CLAUDE_CLI_ROUTE_NOTE;
}

export function isClaudeCliProviderRef(ref: string): boolean {
	return ref.startsWith(`${CLAUDE_CLI_PROVIDER}/`);
}

export function isClaudeCliProviderModel(model: { provider: string }): boolean {
	return model.provider === CLAUDE_CLI_PROVIDER;
}

export function mapAnthropicCompareRefToClaudeCli(ref: string): string | undefined {
	const normalized = ref.toLowerCase();
	const fableOrAnthropic =
		normalized.startsWith("anthropic/") ||
		normalized === "local-gateway/fable-5" ||
		normalized === "claude-cli/fable";
	if (!fableOrAnthropic) return undefined;
	return `${CLAUDE_CLI_PROVIDER}/${CLAUDE_CLI_MODEL}`;
}

export function buildClaudeCliCompareModel(): ClaudeCliCompareModel {
	return {
		provider: CLAUDE_CLI_PROVIDER,
		id: CLAUDE_CLI_MODEL,
		name: "Claude Code Fable (subscription alias, read-only compare with tools)",
		api: "claude-code-cli" as Api,
		reasoning: true,
		input: ["text"],
		cost: { input: 0, output: 0, cacheRead: 0, cacheWrite: 0 },
		contextWindow: 200000,
		maxTokens: 64000,
		baseUrl: "claude://local-cli",
	} satisfies ClaudeCliCompareModel;
}

function getClaudeCliCompareEffort(_reasoning: SimpleStreamOptions["reasoning"]): "xhigh" {
	return "xhigh";
}

function flattenStructuredContent(content: unknown): string {
	if (typeof content === "string") return content.trim();
	if (!Array.isArray(content)) return "";
	return content
		.map((part) => {
			if (!part || typeof part !== "object") return "";
			const candidate = part as Record<string, unknown>;
			switch (candidate.type) {
				case "text":
					return typeof candidate.text === "string" ? candidate.text : "";
				case "thinking":
					return typeof candidate.thinking === "string" ? candidate.thinking : "";
				case "image":
					return "[image omitted]";
				case "toolCall":
					return `[tool call${typeof candidate.name === "string" ? `: ${candidate.name}` : ""}]`;
				case "toolResult": {
					const prefix = `[tool result${typeof candidate.name === "string" ? `: ${candidate.name}` : ""}]`;
					const nested = flattenStructuredContent(candidate.content);
					return nested ? `${prefix}\n${nested}` : prefix;
				}
				default:
					return typeof candidate.text === "string" ? candidate.text : "";
			}
		})
		.filter(Boolean)
		.join("\n")
		.trim();
}

function formatContextMessage(message: unknown): string {
	if (!message || typeof message !== "object") return "";
	const candidate = message as Record<string, unknown>;
	const role =
		candidate.role === "assistant"
			? "Assistant"
			: candidate.role === "user"
				? "User"
				: candidate.role === "tool"
					? "Tool"
					: candidate.role === "system"
						? "System"
						: "Message";
	const content = flattenStructuredContent(candidate.content);
	if (!content) return `${role}: [no text content]`;
	return `${role}:\n${content}`;
}

function buildClaudeCliComparePrompt(context: Context): string {
	const messages = Array.isArray(context.messages) ? context.messages : [];
	const currentPrompt = messages.length > 0 ? formatContextMessage(messages[messages.length - 1]) : "";
	const priorMessages = messages.slice(0, -1).map(formatContextMessage).filter(Boolean);
	return [
		"You are participating in Pi's multi-model compare mode.",
		"This lane is read-only. You may inspect local files and use configured web/MCP tools when they materially improve the answer.",
		"Do not modify files, do not write patches, and do not run shell commands.",
		"Use the provided conversation context only as background. Answer the current prompt directly.",
		context.systemPrompt?.trim() ? `[SYSTEM PROMPT]\n${context.systemPrompt.trim()}` : undefined,
		priorMessages.length > 0 ? `[CONVERSATION CONTEXT]\n${priorMessages.join("\n\n")}` : undefined,
		currentPrompt ? `[CURRENT PROMPT]\n${currentPrompt}` : undefined,
	]
		.filter(Boolean)
		.join("\n\n")
		.trim();
}

function applyClaudeCliUsage(model: Model<Api>, output: AssistantMessage, usageLike: Record<string, unknown> | undefined): void {
	if (!usageLike) return;
	output.usage.input = typeof usageLike.input_tokens === "number" ? usageLike.input_tokens : output.usage.input;
	output.usage.output = typeof usageLike.output_tokens === "number" ? usageLike.output_tokens : output.usage.output;
	output.usage.cacheRead =
		typeof usageLike.cache_read_input_tokens === "number" ? usageLike.cache_read_input_tokens : output.usage.cacheRead;
	output.usage.cacheWrite =
		typeof usageLike.cache_creation_input_tokens === "number"
			? usageLike.cache_creation_input_tokens
			: output.usage.cacheWrite;
	output.usage.totalTokens = output.usage.input + output.usage.output + output.usage.cacheRead + output.usage.cacheWrite;
	calculateCost(model, output.usage);
}

function mapClaudeCliStopReason(reason: unknown): AssistantMessage["stopReason"] {
	switch (reason) {
		case "end_turn":
		case "stop_sequence":
			return "stop";
		case "max_tokens":
		case "max_output_tokens":
		case "model_context_window_exceeded":
			return "length";
		case "tool_use":
		case "pause_turn":
			return "toolUse";
		case "aborted":
		case "cancelled":
			return "aborted";
		case "error":
			return "error";
		default:
			return "stop";
	}
}

function ensureFinalTextBlock(output: AssistantMessage, text: string): number {
	const contentIndex = output.content.findIndex((part) => part.type === "text");
	if (contentIndex >= 0) {
		const block = output.content[contentIndex] as Extract<AssistantMessage["content"][number], { type: "text" }>;
		if (!block.text) block.text = text;
		return contentIndex;
	}
	output.content.push({ type: "text", text });
	return output.content.length - 1;
}

function buildClaudeCliArgs(model: Model<Api>, options?: SimpleStreamOptions): string[] {
	const args = [
		"-p",
		"--verbose",
		"--output-format",
		"stream-json",
		"--include-partial-messages",
		"--no-session-persistence",
		"--permission-mode",
		"auto",
		"--allowedTools",
		CLAUDE_CLI_ALLOWED_TOOLS,
		"--disable-slash-commands",
		"--model",
		model.id,
		"--effort",
		getClaudeCliCompareEffort(options?.reasoning),
	];
	return args;
}

export function streamClaudeCliCompare(
	model: Model<Api>,
	context: Context,
	options?: SimpleStreamOptions,
): AssistantMessageEventStream {
	const stream = createAssistantMessageEventStream();

	(async () => {
		const output: AssistantMessage = {
			role: "assistant",
			content: [],
			api: model.api,
			provider: model.provider,
			model: model.id,
			usage: {
				input: 0,
				output: 0,
				cacheRead: 0,
				cacheWrite: 0,
				totalTokens: 0,
				cost: { input: 0, output: 0, cacheRead: 0, cacheWrite: 0, total: 0 },
			},
			stopReason: "stop",
			timestamp: Date.now(),
		};

		const availability = getClaudeCliAvailability();
		if (!availability.ok) {
			output.stopReason = "error";
			output.errorMessage = availability.reason ?? "claude CLI is not available";
			stream.push({ type: "error", reason: "error", error: output });
			stream.end();
			return;
		}

		const prompt = buildClaudeCliComparePrompt(context);
		const args = buildClaudeCliArgs(model, options);
		const contentIndices = new Map<number, number>();
		let stdoutBuffer = "";
		let stderrBuffer = "";
		let finalResultSeen = false;
		let finished = false;

		const finishWithError = (reason: "error" | "aborted", message: string) => {
			if (finished) return;
			finished = true;
			output.stopReason = reason;
			output.errorMessage = message;
			stream.push({ type: "error", reason, error: output });
			stream.end();
		};

		const finishWithDone = () => {
			if (finished) return;
			finished = true;
			stream.push({ type: "done", reason: output.stopReason as "stop" | "length" | "toolUse", message: output });
			stream.end();
		};

		stream.push({ type: "start", partial: output });

		let proc;
		try {
			proc = spawn("claude", args, {
				cwd: process.cwd(),
				stdio: ["pipe", "pipe", "pipe"],
				env: { ...process.env, NO_COLOR: "1" },
			});
		} catch (error) {
			finishWithError("error", error instanceof Error ? error.message : String(error));
			return;
		}

		const terminateProcess = (signal: NodeJS.Signals = "SIGTERM") => {
			if (!proc || proc.killed) return;
			try {
				proc.kill(signal);
			} catch {
				// Ignore kill errors.
			}
		};

		const abortHandler = () => {
			terminateProcess("SIGTERM");
			setTimeout(() => terminateProcess("SIGKILL"), 1000).unref();
		};
		options?.signal?.addEventListener("abort", abortHandler, { once: true });

		const processStdoutLine = (line: string) => {
			const trimmed = line.trim();
			if (!trimmed) return;
			let payload: Record<string, unknown>;
			try {
				payload = JSON.parse(trimmed) as Record<string, unknown>;
			} catch {
				return;
			}

			if (payload.type === "stream_event" && payload.event && typeof payload.event === "object") {
				const event = payload.event as Record<string, unknown>;
				if (event.type === "message_start" && event.message && typeof event.message === "object") {
					applyClaudeCliUsage(model, output, (event.message as Record<string, unknown>).usage as Record<string, unknown> | undefined);
					return;
				}
				if (event.type === "content_block_start" && typeof event.index === "number" && event.content_block && typeof event.content_block === "object") {
					const block = event.content_block as Record<string, unknown>;
					if (block.type === "text") {
						output.content.push({ type: "text", text: "" });
						const contentIndex = output.content.length - 1;
						contentIndices.set(event.index, contentIndex);
						stream.push({ type: "text_start", contentIndex, partial: output });
						return;
					}
					if (block.type === "thinking") {
						output.content.push({ type: "thinking", thinking: "", thinkingSignature: "" });
						const contentIndex = output.content.length - 1;
						contentIndices.set(event.index, contentIndex);
						stream.push({ type: "thinking_start", contentIndex, partial: output });
					}
					return;
				}
				if (event.type === "content_block_delta" && typeof event.index === "number" && event.delta && typeof event.delta === "object") {
					const contentIndex = contentIndices.get(event.index);
					if (contentIndex === undefined) return;
					const block = output.content[contentIndex] as AssistantMessage["content"][number] | undefined;
					const delta = event.delta as Record<string, unknown>;
					if (delta.type === "text_delta" && block?.type === "text" && typeof delta.text === "string") {
						block.text += delta.text;
						stream.push({ type: "text_delta", contentIndex, delta: delta.text, partial: output });
						return;
					}
					if (delta.type === "thinking_delta" && block?.type === "thinking" && typeof delta.thinking === "string") {
						block.thinking += delta.thinking;
						stream.push({ type: "thinking_delta", contentIndex, delta: delta.thinking, partial: output });
					}
					return;
				}
				if (event.type === "content_block_stop" && typeof event.index === "number") {
					const contentIndex = contentIndices.get(event.index);
					if (contentIndex === undefined) return;
					const block = output.content[contentIndex] as AssistantMessage["content"][number] | undefined;
					if (block?.type === "text") {
						stream.push({ type: "text_end", contentIndex, content: block.text, partial: output });
						return;
					}
					if (block?.type === "thinking") {
						stream.push({ type: "thinking_end", contentIndex, content: block.thinking, partial: output });
					}
					return;
				}
				if (event.type === "message_delta") {
					if (event.delta && typeof event.delta === "object") {
						const delta = event.delta as Record<string, unknown>;
						if (delta.stop_reason !== undefined) output.stopReason = mapClaudeCliStopReason(delta.stop_reason);
					}
					applyClaudeCliUsage(model, output, event.usage as Record<string, unknown> | undefined);
				}
				return;
			}

			if (payload.type === "result") {
				finalResultSeen = true;
				applyClaudeCliUsage(model, output, payload.usage as Record<string, unknown> | undefined);
				const resultText = typeof payload.result === "string" ? payload.result.trim() : "";
				if (resultText && output.content.length === 0) {
					const contentIndex = ensureFinalTextBlock(output, resultText);
					stream.push({ type: "text_start", contentIndex, partial: output });
					stream.push({ type: "text_delta", contentIndex, delta: resultText, partial: output });
					stream.push({ type: "text_end", contentIndex, content: resultText, partial: output });
				}
				const stopReason = payload.stop_reason ?? payload.terminal_reason;
				output.stopReason = mapClaudeCliStopReason(stopReason);
				if (payload.subtype === "success" || payload.is_error === false) {
					finishWithDone();
					return;
				}
				finishWithError("error", resultText || stderrBuffer.trim() || "Claude CLI compare request failed");
			}
		};

		proc.stdout.setEncoding("utf8");
		proc.stdout.on("data", (chunk: string) => {
			stdoutBuffer += chunk;
			const lines = stdoutBuffer.split(/\r?\n/);
			stdoutBuffer = lines.pop() ?? "";
			for (const line of lines) processStdoutLine(line);
		});

		proc.stderr.setEncoding("utf8");
		proc.stderr.on("data", (chunk: string) => {
			stderrBuffer += chunk;
		});

		proc.on("error", (error) => {
			finishWithError(options?.signal?.aborted ? "aborted" : "error", error.message);
		});

		proc.on("close", (code) => {
			if (stdoutBuffer.trim()) processStdoutLine(stdoutBuffer);
			stdoutBuffer = "";
			options?.signal?.removeEventListener("abort", abortHandler);
			if (finished) return;
			if (options?.signal?.aborted) {
				finishWithError("aborted", "Claude CLI compare request aborted");
				return;
			}
			if (finalResultSeen) {
				finishWithDone();
				return;
			}
			const stderr = stderrBuffer.trim();
			finishWithError("error", stderr || `Claude CLI exited before producing a result (code ${code ?? "unknown"})`);
		});

		proc.stdin.on("error", () => {
			// Ignore broken pipe errors if the process exits early.
		});
		proc.stdin.end(prompt);
	})();

	return stream;
}

export function ensureClaudeCliCompareProvider(pi: ExtensionAPI): ClaudeCliAvailability {
	const availability = getClaudeCliAvailability();
	if (!availability.ok || providerRegistered) return availability;
	pi.registerProvider(CLAUDE_CLI_PROVIDER, {
		baseUrl: "claude://local-cli",
		apiKey: "local-claude-cli",
		api: "claude-code-cli",
		models: [buildClaudeCliCompareModel()],
		streamSimple: streamClaudeCliCompare,
	});
	providerRegistered = true;
	return availability;
}
