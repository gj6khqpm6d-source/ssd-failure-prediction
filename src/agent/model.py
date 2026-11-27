"""Model adapter for any OpenAI-compatible chat service (DeepSeek by default; also Ollama, llama.cpp, vLLM, ...).

Settings: configs/default.yaml -> agent. The key is read from an environment variable and is never written anywhere.
DeepSeek specifics (api-docs.deepseek.com, read 2026-11-25): in thinking mode with tools, `reasoning_content` of earlier
turns must be sent back; only deepseek-flash accepts images.
"""
import base64
import http.client
import json
import os
import time
import urllib.error
import urllib.request
from urllib.parse import urlsplit

from src.agent.loop import Call, Reply

LOCAL = {"localhost", "127.0.0.1", "::1"}


class ModelError(RuntimeError):
    """The service refused or failed; the text never contains the key."""


class _NoRedirect(urllib.request.HTTPRedirectHandler):
    def redirect_request(self, *a, **k):            # following a redirect could send the key to another host
        return None


class ChatModel:
    def __init__(self, c: dict, key: str | None, sleep=time.sleep):
        u = urlsplit(c["base_url"])
        self.local = u.hostname in LOCAL
        if u.scheme != "https" and not self.local:
            raise ModelError("base_url must use https (http is allowed only on this computer)")
        if not key and not self.local:
            raise ModelError(f"set the environment variable {c['key_env']} to your API key")
        self.c, self._key, self._sleep = c, key, sleep
        self.usage = {"calls": 0, "input": 0, "cached_input": 0, "output": 0, "cost_usd_max": 0.0}
        h = [_NoRedirect()] + ([urllib.request.ProxyHandler({})] if self.local else [])
        self._open = urllib.request.build_opener(*h).open

    # ---- translate the loop's messages
    def _messages(self, system: str, messages: list[dict]) -> list[dict]:
        out = [{"role": "system", "content": system}]
        for m in messages:
            if m["role"] == "user":
                out.append({"role": "user", "content": m["text"]})
            elif m["role"] == "assistant":
                out.append(m["reply"].raw)
            else:
                pics = []
                for r in m["results"]:
                    out.append({"role": "tool", "tool_call_id": r["id"], "content": json.dumps(r["result"], ensure_ascii=False)})
                    if r["png"] and self.c["pictures"]:
                        pics.append({"type": "image_url", "image_url": {"url": "data:image/png;base64," + base64.b64encode(r["png"]).decode()}})
                if pics:                             # tool results are text only, so the picture follows as a user message
                    out.append({"role": "user", "content": [{"type": "text", "text": "Your preview as the engineer will see it. Review it."}, *pics]})
        return out

    def _post(self, body: dict) -> dict:
        data = json.dumps(body).encode()
        head = {"Content-Type": "application/json", "User-Agent": "report-agent"} | ({"Authorization": f"Bearer {self._key}"} if self._key else {})
        for attempt in range(3):
            try:
                req = urllib.request.Request(self.c["base_url"].rstrip("/") + "/chat/completions", data, head)
                with self._open(req, timeout=self.c["timeout_seconds"]) as r:
                    return json.loads(r.read())
            except urllib.error.HTTPError as e:
                if e.code in (429, 500, 502, 503) and attempt < 2:
                    self._sleep(5 * (attempt + 1))
                    continue
                text = e.read(400).decode("utf8", "replace")
                raise ModelError(f"HTTP {e.code}: {text.replace(self._key, '***') if self._key else text}") from None
            except (urllib.error.URLError, TimeoutError, ConnectionError, http.client.HTTPException) as e:
                if attempt < 2:
                    self._sleep(5 * (attempt + 1))
                    continue
                raise ModelError(f"no answer from the service: {getattr(e, 'reason', e)}") from None
            except ValueError:
                raise ModelError("the service did not return JSON") from None

    def __call__(self, system: str, messages: list[dict], tools: list[dict]) -> Reply:
        if self.usage["cost_usd_max"] >= self.c["max_cost_usd"]:
            raise ModelError(f"cost limit of ${self.c['max_cost_usd']} reached")
        body = {"model": self.c["model"], "messages": self._messages(system, messages), "max_tokens": self.c["max_output_tokens"], "stream": False,
                "tools": [{"type": "function", "function": {"name": t["name"], "description": t["description"], "parameters": t["input_schema"]}} for t in tools]}
        body |= self.c.get("extra", {})
        r = self._post(body)
        try:
            ch = r["choices"][0]
            msg = ch["message"]
            u = r.get("usage") or {}
        except (KeyError, IndexError, TypeError):
            raise ModelError("unexpected answer from the service") from None
        i, o, hit = u.get("prompt_tokens", 0), u.get("completion_tokens", 0), u.get("prompt_cache_hit_tokens", 0)
        p = self.c["usd_per_million"]
        self.usage["calls"] += 1
        self.usage["input"] += i
        self.usage["cached_input"] += hit
        self.usage["output"] += o
        self.usage["cost_usd_max"] = round(self.usage["cost_usd_max"] + ((i - hit) * p["input"] + hit * p["cached_input"] + o * p["output"]) / 1e6, 6)
        if ch.get("finish_reason") == "length":
            raise ModelError("the answer was cut off; raise agent.max_output_tokens")
        calls = []
        for t in msg.get("tool_calls") or []:
            try:
                args = json.loads(t["function"]["arguments"] or "{}")
            except ValueError:
                args = None
            calls.append(Call(t["id"], t["function"]["name"], args if isinstance(args, dict) else {"invalid_json": True}))
        raw = {"role": "assistant", "content": msg.get("content") or ""}
        raw |= {k: msg[k] for k in ("reasoning_content", "tool_calls") if msg.get(k)}
        return Reply(calls, msg.get("content") or "", raw, i + o)


def make_model(cfg: dict) -> ChatModel:
    c = cfg["agent"]
    return ChatModel(c, os.environ.get(c["key_env"]))
