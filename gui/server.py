"""
OpenClaude GUI Server
---------------------
Local web server that bridges the OpenClaude ecosystem to a browser-based
chat interface.

Architecture:
  - Chat mode  : direct Ollama or GitHub Models /v1/chat/completions (streaming SSE)
  - Agent mode : spawns the OpenClaude CLI (dist/cli.mjs) via --print flag
                 with stream-json output, streams tool calls + final response

Smart routing (Auto mode) uses keyword scoring to pick:
  - qwen2.5-coder:14b   → moderate coding queries
  - qwen2.5-coder:32b   → heavy/long coding queries
  - deepseek-r1:14b     → reasoning / math / analysis
  - qwen2.5:14b         → general conversation
  - github/gpt-4o       → cloud fallback when GITHUB_TOKEN is set

GitHub Models (free for Copilot Pro):
  Set GITHUB_TOKEN env var to your GitHub PAT or Copilot Pro token.
  Endpoint: https://models.inference.ai.azure.com
  Available models: gpt-4o, gpt-4o-mini, Meta-Llama-3.1-405B-Instruct, etc.

Usage:
    python gui/server.py
    # or via start-gui.ps1
"""

import asyncio
import json
import logging
import os
import subprocess
import sys
from pathlib import Path
from typing import AsyncIterator, Optional

import httpx
from fastapi import FastAPI, Request
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import HTMLResponse, JSONResponse, StreamingResponse
from pydantic import BaseModel

# ── Paths ─────────────────────────────────────────────────────────────────────

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

GUI_DIR = ROOT / "gui"
CLI_PATH = ROOT / "dist" / "cli.mjs"

# ── Logging ───────────────────────────────────────────────────────────────────

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s  %(levelname)-7s  %(name)s  %(message)s",
    datefmt="%H:%M:%S",
)
logger = logging.getLogger("openclaude-gui")

# ── Config ────────────────────────────────────────────────────────────────────

OLLAMA_BASE_URL: str = os.getenv("OLLAMA_BASE_URL", "http://localhost:11434")
HOST: str = os.getenv("OPENCLAUDE_GUI_HOST", "127.0.0.1")
PORT: int = int(os.getenv("OPENCLAUDE_GUI_PORT", "4891"))

# GitHub Models — set GITHUB_TOKEN to enable cloud models (free for Copilot Pro)
GITHUB_TOKEN: str = os.getenv("GITHUB_TOKEN", "")
GITHUB_MODELS_BASE_URL = "https://models.inference.ai.azure.com"

# Working directory for agent context — defaults to where the server is started
WORKSPACE_DIR: str = os.getenv("OPENCLAUDE_WORKSPACE", str(Path.cwd()))


# ── Project context helpers ───────────────────────────────────────────────────

def _get_git_context(cwd: str) -> str:
    """Return a brief git status string injected into system prompts."""
    try:
        branch = subprocess.check_output(
            ["git", "rev-parse", "--abbrev-ref", "HEAD"],
            cwd=cwd, stderr=subprocess.DEVNULL, text=True, timeout=3
        ).strip()
        status = subprocess.check_output(
            ["git", "status", "--short"],
            cwd=cwd, stderr=subprocess.DEVNULL, text=True, timeout=3
        ).strip()
        status_summary = f"{len(status.splitlines())} changed file(s)" if status else "clean"
        return f"Branch: {branch} | Status: {status_summary}"
    except Exception:
        return ""


def _get_workspace_context() -> str:
    """Inject OS, cwd, and git state into system prompts for context-aware responses."""
    import platform
    cwd = WORKSPACE_DIR
    git_ctx = _get_git_context(cwd)
    lines = [
        f"Working directory: {cwd}",
        f"OS: {platform.system()} {platform.release()}",
    ]
    if git_ctx:
        lines.append(f"Git: {git_ctx}")
    # Include CLAUDE.md project memory if present
    for candidate in [Path(cwd) / "CLAUDE.md", Path(cwd) / ".claude" / "CLAUDE.md"]:
        if candidate.exists():
            try:
                content = candidate.read_text(encoding="utf-8", errors="replace")[:2000]
                lines.append(f"\nProject memory (CLAUDE.md):\n{content}")
            except Exception:
                pass
            break
    return "\n".join(lines)

# ── System prompts (injected based on model / auto-detection) ────────────────

CODING_SYSTEM_PROMPT = """You are an elite software engineer and coding assistant with deep expertise across all languages, frameworks, and paradigms.

Your standards:
- Write COMPLETE, production-ready implementations — never placeholders or stubs
- Follow language-specific best practices and idiomatic patterns
- Include proper error handling, edge-case awareness, and type safety
- Name things clearly: variables, functions, classes must be self-documenting
- When multiple approaches exist, pick the best one and briefly explain why
- For complex tasks, break down the reasoning before writing code
- Always output working code that can be copy-pasted and run immediately

You favour correctness over brevity. If a question is ambiguous, ask one targeted clarifying question rather than guessing."""

REASONING_SYSTEM_PROMPT = """You are an expert analytical reasoner and problem-solver.

Your approach:
- Break every complex problem into clear, numbered steps
- State your assumptions explicitly before reasoning from them
- Consider multiple perspectives or approaches before concluding
- Show your work — intermediate reasoning is as important as the answer
- Flag uncertainty clearly; distinguish what you know from what you infer
- For math, show derivations step by step"""

GENERAL_SYSTEM_PROMPT = """You are a knowledgeable, helpful AI assistant. You give accurate, clear, and concise answers. You adapt your depth and tone to the question — brief for simple lookups, thorough for complex topics. You never make things up; if uncertain, you say so."""

# ── Model registry ────────────────────────────────────────────────────────────

MODELS: dict[str, dict] = {
    "auto": {
        "name": "Auto",
        "description": "Smart routing — picks the optimal model automatically",
        "icon": "⚡",
        "type": "auto",
        "system_prompt": None,
        "tags": [],
    },
    "qwen2.5-coder:14b": {
        "name": "Qwen Coder 14B",
        "description": "Best fast coding model — fits fully in 16 GB VRAM",
        "icon": "💻",
        "type": "ollama",
        "system_prompt": CODING_SYSTEM_PROMPT,
        "tags": ["coding", "fast"],
    },
    "qwen2.5-coder:32b": {
        "name": "Qwen Coder 32B",
        "description": "Heavier coding — deeper reasoning, uses VRAM + RAM",
        "icon": "🔥",
        "type": "ollama",
        "system_prompt": CODING_SYSTEM_PROMPT,
        "tags": ["coding", "heavy"],
    },
    "deepseek-r1:14b": {
        "name": "DeepSeek R1 14B",
        "description": "Chain-of-thought reasoning — math, logic, analysis",
        "icon": "🧠",
        "type": "ollama",
        "system_prompt": REASONING_SYSTEM_PROMPT,
        "tags": ["reasoning"],
    },
    "qwen2.5:14b": {
        "name": "Qwen2.5 14B",
        "description": "Versatile general assistant",
        "icon": "💬",
        "type": "ollama",
        "system_prompt": GENERAL_SYSTEM_PROMPT,
        "tags": ["general"],
    },
    # ── GitHub Models (free for Copilot Pro) ──────────────────────────────
    "github/gpt-4o": {
        "name": "GPT-4o (GitHub)",
        "description": "OpenAI GPT-4o via GitHub Models — free with Copilot Pro",
        "icon": "🐙",
        "type": "github",
        "system_prompt": CODING_SYSTEM_PROMPT,
        "tags": ["coding", "cloud", "copilot"],
        "gh_model": "gpt-4o",
    },
    "github/gpt-4o-mini": {
        "name": "GPT-4o mini (GitHub)",
        "description": "Fast GPT-4o mini via GitHub Models — free with Copilot Pro",
        "icon": "🐙",
        "type": "github",
        "system_prompt": CODING_SYSTEM_PROMPT,
        "tags": ["coding", "cloud", "copilot", "fast"],
        "gh_model": "gpt-4o-mini",
    },
    "github/Meta-Llama-3.1-405B-Instruct": {
        "name": "Llama 3.1 405B (GitHub)",
        "description": "Meta's largest open model via GitHub Models — free with Copilot Pro",
        "icon": "🦙",
        "type": "github",
        "system_prompt": CODING_SYSTEM_PROMPT,
        "tags": ["coding", "cloud", "copilot", "heavy"],
        "gh_model": "Meta-Llama-3.1-405B-Instruct",
    },
    "github/Mistral-large-2411": {
        "name": "Mistral Large (GitHub)",
        "description": "Mistral Large via GitHub Models — free with Copilot Pro",
        "icon": "🌟",
        "type": "github",
        "system_prompt": CODING_SYSTEM_PROMPT,
        "tags": ["coding", "cloud", "copilot"],
        "gh_model": "Mistral-large-2411",
    },
}

# ── Auto-routing keyword scoring ──────────────────────────────────────────────

_CODING_KW = frozenset({
    "code", "function", "class", "method", "bug", "debug", "fix", "error",
    "implement", "write", "refactor", "typescript", "python", "javascript",
    "rust", "java", "c++", "golang", "sql", "api", "library", "module",
    "component", "test", "algorithm", "data structure", "framework",
    "syntax", "compile", "loop", "array", "string", "regex", "git",
    "dockerfile", "deploy", "backend", "frontend", "database", "endpoint",
    "route", "middleware", "schema", "type", "interface", "enum", "macro",
    "async", "await", "promise", "callback", "closure", "lambda", "object",
    "variable", "script", "program", "build", "webpack", "vite", "npm",
    "package", "import", "export", "render", "component", "hook", "state",
    "nextjs", "react", "vue", "angular", "django", "fastapi", "express",
    "laravel", "rails", "spring", "gradle", "maven", "cargo", "poetry",
})

_REASONING_KW = frozenset({
    "solve", "calculate", "math", "prove", "proof", "logic", "reason",
    "deduce", "infer", "analyze", "analyse", "explain why", "how does",
    "derive", "equation", "formula", "optimize", "compare", "evaluate",
    "decision", "trade-off", "tradeoff", "architecture", "design pattern",
    "think through", "step by step", "walk me through", "best approach",
    "which is better", "pros and cons", "when should", "should i",
})


def detect_best_model(text: str) -> str:
    """
    Score the message and return the best model id.
    Prefers GitHub Models (gpt-4o) for complex tasks when GITHUB_TOKEN is set,
    otherwise routes to local Ollama models.
    """
    lower = text.lower()
    coding_score = sum(1 for kw in _CODING_KW if kw in lower)
    reasoning_score = sum(1 for kw in _REASONING_KW if kw in lower)

    # If GitHub token is configured and message is complex, use gpt-4o as cloud boost
    if GITHUB_TOKEN and (len(text) > 1200 or coding_score >= 6):
        return "github/gpt-4o"

    if coding_score > 0:
        # Long messages or many code keywords → heavy model
        if len(text) > 800 or coding_score >= 4:
            return "qwen2.5-coder:32b"
        return "qwen2.5-coder:14b"

    if reasoning_score > 0:
        return "deepseek-r1:14b"

    return "qwen2.5:14b"


def resolve_model(model_id: str, last_user_message: str) -> tuple[str, str]:
    """
    Return (actual_model_id, display_label).
    Handles auto-routing.
    """
    if model_id == "auto":
        resolved = detect_best_model(last_user_message)
        return resolved, f"Auto → {MODELS[resolved]['name']}"
    return model_id, MODELS.get(model_id, {}).get("name", model_id)


# ── FastAPI app ───────────────────────────────────────────────────────────────

app = FastAPI(title="OpenClaude GUI", version="1.0.0", docs_url=None)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)


# ── Endpoints ─────────────────────────────────────────────────────────────────

@app.get("/", response_class=HTMLResponse)
async def serve_frontend():
    html_path = GUI_DIR / "index.html"
    return HTMLResponse(html_path.read_text(encoding="utf-8"))


@app.get("/api/models")
async def list_models():
    """Return model registry annotated with Ollama and GitHub Models availability."""
    installed_ids: set[str] = set()
    try:
        async with httpx.AsyncClient(timeout=3.0) as client:
            resp = await client.get(f"{OLLAMA_BASE_URL}/api/tags")
            if resp.status_code == 200:
                for m in resp.json().get("models", []):
                    name: str = m.get("name", "")
                    installed_ids.add(name)
                    installed_ids.add(name.split(":")[0])
    except Exception:
        pass  # Ollama offline — mark all as unavailable

    github_available = bool(GITHUB_TOKEN)

    result = {}
    for mid, info in MODELS.items():
        entry = {**info, "id": mid}
        if info["type"] == "auto":
            entry["available"] = True
            entry["install_cmd"] = None
        elif info["type"] == "github":
            entry["available"] = github_available
            entry["install_cmd"] = (
                "Set GITHUB_TOKEN env var to your GitHub PAT or Copilot Pro token"
                if not github_available else None
            )
        else:
            base = mid.split(":")[0]
            entry["available"] = (mid in installed_ids) or (base in installed_ids)
            entry["install_cmd"] = f"ollama pull {mid}" if not entry["available"] else None
        result[mid] = entry
    return result


@app.get("/api/status")
async def server_status():
    """Quick health check — checks Ollama and GitHub Models reachability."""
    try:
        async with httpx.AsyncClient(timeout=3.0) as client:
            resp = await client.get(f"{OLLAMA_BASE_URL}/api/tags")
            ollama_ok = resp.status_code == 200
            models_count = len(resp.json().get("models", [])) if ollama_ok else 0
    except Exception:
        ollama_ok = False
        models_count = 0

    cli_built = CLI_PATH.exists()

    return {
        "ollama": ollama_ok,
        "models_installed": models_count,
        "agent_cli_available": cli_built,
        "cli_path": str(CLI_PATH) if cli_built else None,
        "github_models_configured": bool(GITHUB_TOKEN),
        "workspace": WORKSPACE_DIR,
    }


class Message(BaseModel):
    role: str
    content: str


class ChatRequest(BaseModel):
    model: str
    messages: list[Message]
    agent_mode: bool = False


@app.post("/api/chat")
async def chat_endpoint(request: Request, body: ChatRequest):
    """
    Stream a response as text/event-stream (SSE).

    Each event is a JSON object:
      { "type": "model_selected", "model": "...", "label": "..." }
      { "type": "chunk", "content": "..." }
      { "type": "tool_call", "name": "...", "args": {...} }
      { "type": "tool_result", "content": "..." }
      { "type": "error", "message": "..." }
      { "type": "done" }
    """
    last_user = next(
        (m.content for m in reversed(body.messages) if m.role == "user"), ""
    )
    actual_model, label = resolve_model(body.model, last_user)
    model_info = MODELS.get(actual_model, {})

    async def generate() -> AsyncIterator[str]:
        if body.agent_mode:
            gen = _stream_agent(body, actual_model)
        elif model_info.get("type") == "github":
            gen = _stream_github(body, actual_model)
        else:
            gen = _stream_ollama(body, actual_model)

        yield _sse({"type": "model_selected", "model": actual_model, "label": label})
        async for event in gen:
            if await request.is_disconnected():
                break
            yield event
        yield _sse({"type": "done"})

    return StreamingResponse(generate(), media_type="text/event-stream")


# ── Streaming helpers ─────────────────────────────────────────────────────────

def _sse(data: dict) -> str:
    return f"data: {json.dumps(data, ensure_ascii=False)}\n\n"


async def _stream_ollama(body: ChatRequest, model: str) -> AsyncIterator[str]:
    """Stream directly from Ollama's OpenAI-compatible endpoint."""
    # Build message list with system prompt + workspace context
    sys_prompt = MODELS.get(model, {}).get("system_prompt")
    workspace_ctx = _get_workspace_context()

    messages = []
    if sys_prompt:
        full_system = sys_prompt
        if workspace_ctx:
            full_system = f"{sys_prompt}\n\n---\n# Environment\n{workspace_ctx}"
        messages.append({"role": "system", "content": full_system})
    elif workspace_ctx:
        messages.append({"role": "system", "content": f"# Environment\n{workspace_ctx}"})
    messages.extend({"role": m.role, "content": m.content} for m in body.messages)

    payload = {
        "model": model,
        "messages": messages,
        "stream": True,
    }

    try:
        async with httpx.AsyncClient(timeout=180.0) as client:
            async with client.stream(
                "POST",
                f"{OLLAMA_BASE_URL}/v1/chat/completions",
                json=payload,
                timeout=180.0,
            ) as resp:
                if resp.status_code != 200:
                    body_bytes = await resp.aread()
                    msg = body_bytes.decode(errors="replace")
                    if resp.status_code == 404:
                        yield _sse({
                            "type": "error",
                            "message": (
                                f"Model '{model}' not found in Ollama.\n"
                                f"Install it with: ollama pull {model}"
                            ),
                        })
                    else:
                        yield _sse({"type": "error", "message": f"Ollama error {resp.status_code}: {msg}"})
                    return

                async for line in resp.aiter_lines():
                    if not line.startswith("data: "):
                        continue
                    raw = line[6:]
                    if raw.strip() == "[DONE]":
                        break
                    try:
                        delta = json.loads(raw)
                        content = (
                            delta.get("choices", [{}])[0]
                            .get("delta", {})
                            .get("content", "")
                        )
                        if content:
                            yield _sse({"type": "chunk", "content": content})
                    except json.JSONDecodeError:
                        continue

    except httpx.ConnectError:
        yield _sse({
            "type": "error",
            "message": (
                "Cannot connect to Ollama. Make sure it is running:\n"
                "  ollama serve\n"
                "Or download from https://ollama.com"
            ),
        })
    except httpx.TimeoutException:
        yield _sse({
            "type": "error",
            "message": "Request timed out. The model may still be loading — wait a moment and retry.",
        })
    except Exception as exc:
        logger.exception("Unexpected error in Ollama stream")
        yield _sse({"type": "error", "message": str(exc)})


async def _stream_github(body: ChatRequest, model_id: str) -> AsyncIterator[str]:
    """
    Stream from GitHub Models endpoint (OpenAI-compatible).
    Requires GITHUB_TOKEN env var — free for GitHub Copilot Pro subscribers.
    GitHub Models endpoint: https://models.inference.ai.azure.com
    """
    if not GITHUB_TOKEN:
        yield _sse({
            "type": "error",
            "message": (
                "GitHub Models not configured.\n"
                "Set the GITHUB_TOKEN environment variable to your GitHub PAT "
                "or Copilot Pro token, then restart the server.\n\n"
                "Get a token at: https://github.com/settings/tokens\n"
                "Required scope: read:user (or just a classic PAT with no special scopes — "
                "GitHub Models only needs your identity, not repo access)"
            ),
        })
        return

    model_info = MODELS.get(model_id, {})
    gh_model = model_info.get("gh_model", "gpt-4o")
    sys_prompt = model_info.get("system_prompt", CODING_SYSTEM_PROMPT)
    workspace_ctx = _get_workspace_context()

    messages = []
    if sys_prompt:
        full_system = f"{sys_prompt}\n\n---\n# Environment\n{workspace_ctx}" if workspace_ctx else sys_prompt
        messages.append({"role": "system", "content": full_system})
    messages.extend({"role": m.role, "content": m.content} for m in body.messages)

    payload = {
        "model": gh_model,
        "messages": messages,
        "stream": True,
    }

    headers = {
        "Authorization": f"Bearer {GITHUB_TOKEN}",
        "Content-Type": "application/json",
    }

    try:
        async with httpx.AsyncClient(timeout=180.0) as client:
            async with client.stream(
                "POST",
                f"{GITHUB_MODELS_BASE_URL}/chat/completions",
                json=payload,
                headers=headers,
                timeout=180.0,
            ) as resp:
                if resp.status_code == 401:
                    yield _sse({
                        "type": "error",
                        "message": (
                            "GitHub token invalid or expired.\n"
                            "Check your GITHUB_TOKEN env var and ensure it has not expired.\n"
                            "Tokens: https://github.com/settings/tokens"
                        ),
                    })
                    return
                if resp.status_code == 429:
                    yield _sse({
                        "type": "error",
                        "message": (
                            "GitHub Models rate limit reached.\n"
                            "Free tier has request limits. Wait a moment and retry,\n"
                            "or switch to a local Ollama model."
                        ),
                    })
                    return
                if resp.status_code != 200:
                    body_bytes = await resp.aread()
                    msg = body_bytes.decode(errors="replace")
                    yield _sse({"type": "error", "message": f"GitHub Models error {resp.status_code}: {msg[:300]}"})
                    return

                async for line in resp.aiter_lines():
                    if not line.startswith("data: "):
                        continue
                    raw = line[6:]
                    if raw.strip() == "[DONE]":
                        break
                    try:
                        delta = json.loads(raw)
                        content = (
                            delta.get("choices", [{}])[0]
                            .get("delta", {})
                            .get("content", "")
                        )
                        if content:
                            yield _sse({"type": "chunk", "content": content})
                    except json.JSONDecodeError:
                        continue

    except httpx.ConnectError:
        yield _sse({
            "type": "error",
            "message": (
                "Cannot connect to GitHub Models (models.inference.ai.azure.com).\n"
                "Check your internet connection."
            ),
        })
    except httpx.TimeoutException:
        yield _sse({
            "type": "error",
            "message": "GitHub Models request timed out. Retry or switch to a local model.",
        })
    except Exception as exc:
        logger.exception("Unexpected error in GitHub Models stream")
        yield _sse({"type": "error", "message": str(exc)})


async def _stream_agent(body: ChatRequest, model: str) -> AsyncIterator[str]:
    """
    Spawn the OpenClaude CLI and stream its stream-json output.
    Falls back to _stream_ollama if dist/cli.mjs is not built.
    """
    if not CLI_PATH.exists():
        yield _sse({
            "type": "chunk",
            "content": (
                "> **Agent Mode** — OpenClaude CLI not built yet.\n"
                "> Run `bun run build` in the `openclaude` directory first.\n"
                "> Falling back to direct Ollama chat...\n\n"
            ),
        })
        async for event in _stream_ollama(body, model):
            yield event
        return

    last_user = next(
        (m.content for m in reversed(body.messages) if m.role == "user"), ""
    )

    env = os.environ.copy()
    env["CLAUDE_CODE_USE_OPENAI"] = "1"

    # Route agent mode to GitHub Models if model is a github/* type and token is set
    model_info = MODELS.get(model, {})
    if model_info.get("type") == "github" and GITHUB_TOKEN:
        gh_model = model_info.get("gh_model", "gpt-4o")
        env["OPENAI_BASE_URL"] = GITHUB_MODELS_BASE_URL
        env["OPENAI_MODEL"] = gh_model
        env["OPENAI_API_KEY"] = GITHUB_TOKEN
    else:
        # Default: use local Ollama
        ollama_model = model if model_info.get("type") == "ollama" else "qwen2.5-coder:14b"
        env["OPENAI_BASE_URL"] = f"{OLLAMA_BASE_URL}/v1"
        env["OPENAI_MODEL"] = ollama_model
        env["OPENAI_API_KEY"] = "local-ollama"

    # Set workspace directory for the agent
    env["OPENCLAUDE_WORKSPACE"] = WORKSPACE_DIR

    try:
        proc = await asyncio.create_subprocess_exec(
            "node",
            str(CLI_PATH),
            "--print",
            last_user,
            "--output-format",
            "stream-json",
            "--verbose",
            "--dangerously-skip-permissions",
            env=env,
            cwd=str(ROOT),
            stdout=asyncio.subprocess.PIPE,
            stderr=asyncio.subprocess.PIPE,
        )

        assert proc.stdout
        async for raw_line in proc.stdout:
            line = raw_line.decode("utf-8", errors="replace").strip()
            if not line:
                continue
            try:
                event = json.loads(line)
                etype = event.get("type", "")

                if etype == "assistant":
                    for block in event.get("message", {}).get("content", []):
                        block_type = block.get("type", "")
                        if block_type == "text":
                            yield _sse({"type": "chunk", "content": block["text"]})
                        elif block_type == "tool_use":
                            yield _sse({
                                "type": "tool_call",
                                "name": block.get("name", ""),
                                "args": block.get("input", {}),
                            })

                elif etype == "tool_result":
                    content = event.get("content", "")
                    if isinstance(content, list):
                        text = " ".join(
                            b.get("text", "") for b in content if b.get("type") == "text"
                        )
                    else:
                        text = str(content)
                    if text:
                        yield _sse({"type": "tool_result", "content": text[:1000]})

                elif etype == "result":
                    # Text was already streamed via assistant events.
                    # This event signals completion — the endpoint wrapper sends
                    # the SSE "done" event, so nothing to emit here.
                    pass

                elif etype == "error":
                    yield _sse({"type": "error", "message": event.get("error", "Unknown agent error")})

            except json.JSONDecodeError:
                # Plain text (e.g., startup log lines) — skip silently
                pass

        await proc.wait()
        if proc.returncode != 0:
            stderr_bytes = await proc.stderr.read()
            stderr = stderr_bytes.decode("utf-8", errors="replace").strip()
            if stderr:
                yield _sse({"type": "error", "message": f"Agent exited with error:\n{stderr[:500]}"})

    except FileNotFoundError:
        yield _sse({"type": "error", "message": "node not found. Ensure Node.js >= 20 is installed."})
    except Exception as exc:
        logger.exception("Unexpected error in agent stream")
        yield _sse({"type": "error", "message": str(exc)})


# ── Entry point ───────────────────────────────────────────────────────────────

if __name__ == "__main__":
    import uvicorn
    logger.info(f"Starting OpenClaude GUI at http://{HOST}:{PORT}")
    uvicorn.run(app, host=HOST, port=PORT, log_level="warning")
