"""Model adapter against a fake service on this computer. No real service is contacted.   python -m pytest -q"""
import json
import threading
from http.server import BaseHTTPRequestHandler, HTTPServer

import pytest

from src.agent import loop, model as M
from src.agent.loop import Call, Reply
from src.config import load_config
from tests.test_agent import ctx, panel

KEY = "test-key-for-fake-server"


class Service:
    def __init__(self, *answers):
        self.answers, self.seen, self.heads = list(answers), [], []
        me = self

        class H(BaseHTTPRequestHandler):
            def do_POST(self):
                me.seen.append(json.loads(self.rfile.read(int(self.headers["Content-Length"]))))
                me.heads.append(dict(self.headers))
                a = me.answers.pop(0) if len(me.answers) > 1 else me.answers[0]
                code, body, extra = a if isinstance(a, tuple) else (200, a, {})
                self.send_response(code)
                for k, v in extra.items():
                    self.send_header(k, v)
                self.end_headers()
                self.wfile.write((body if isinstance(body, str) else json.dumps(body)).encode())

            def log_message(self, *a):
                pass
        self.s = HTTPServer(("127.0.0.1", 0), H)
        threading.Thread(target=self.s.serve_forever, daemon=True).start()
        self.url = f"http://127.0.0.1:{self.s.server_port}"


def answer(*calls, text="", finish="tool_calls", think="I think"):
    return {"choices": [{"finish_reason": finish, "message": {"role": "assistant", "content": text, "reasoning_content": think, "tool_calls": [
        {"id": f"c{i}", "type": "function", "function": {"name": n, "arguments": a if isinstance(a, str) else json.dumps(a)}} for i, (n, a) in enumerate(calls)]}}],
        "usage": {"prompt_tokens": 1000, "completion_tokens": 100, "prompt_cache_hit_tokens": 400}}


def conf(url, **k):
    return {**load_config()["agent"], "base_url": url, **k}


def make(s, **k):
    return M.ChatModel(conf(s.url, **k), KEY, sleep=lambda x: None)


def test_whole_loop_through_the_adapter():
    item = {"drives": [0], "title": "New damage", "message": "Bad blocks stand at {e1.value_now}.", "reason": "Not easy to see.", "panels": [panel(signals=["r_241"])], "resources": []}
    s = Service(answer(("describe_change", {"drive": 0, "signal": "r_241"})), answer(("preview", {"items": [item]})), answer(("submit", {"items": [item]})))
    m = make(s)
    res = loop.run(ctx(), m, picture=lambda items: b"\x89PNGfake")
    assert res["status"] == "accepted"
    first, second, third = s.seen
    assert first["model"] == "deepseek-flash" and {t["function"]["name"] for t in first["tools"]} >= {"describe_change", "preview", "submit"}
    a = second["messages"][2]                                                       # reasoning and tool calls go back unchanged
    assert a["reasoning_content"] == "I think" and a["tool_calls"][0]["id"] == second["messages"][3]["tool_call_id"]
    assert third["messages"][-1]["content"][1]["image_url"]["url"].startswith("data:image/png;base64,")
    assert m.usage["calls"] == 3 and m.usage["input"] == 3000 and m.usage["cost_usd_max"] > 0


def test_pictures_can_be_switched_off():
    m = make(Service(answer()), pictures=False)
    msgs = m._messages("s", [{"role": "tool", "results": [{"id": "x", "name": "preview", "result": {}, "png": b"1"}]}])
    assert all(isinstance(x["content"], str) for x in msgs)


def test_key_is_required_sent_once_and_never_shown(tmp_path):
    with pytest.raises(M.ModelError, match="DEEPSEEK_API_KEY"):
        M.ChatModel(conf("https://api.deepseek.com"), None)
    s = Service((401, f"bad key {KEY}", {}))
    with pytest.raises(M.ModelError) as e:
        make(s)("s", [], [])
    assert KEY not in str(e.value) and s.heads[0]["Authorization"] == f"Bearer {KEY}"
    res = loop.run(ctx(), make(s))
    assert res["status"] == "failed" and KEY not in json.dumps(res, default=str)


def test_http_to_another_computer_is_refused():
    with pytest.raises(M.ModelError, match="https"):
        M.ChatModel(conf("http://example.com"), KEY)


def test_redirects_are_not_followed():
    other = Service(answer())
    s = Service((302, "", {"Location": other.url}))
    with pytest.raises(M.ModelError, match="302"):
        make(s)("s", [], [])
    assert other.seen == []


def test_busy_service_is_retried_and_wrong_key_is_not():
    s = Service((503, "busy", {}), (429, "slow", {}), answer(("nothing_to_add", {"reason": "x"})))
    assert make(s)("s", [], []).calls[0].name == "nothing_to_add" and len(s.seen) == 3
    s = Service((402, "no balance", {}))
    with pytest.raises(M.ModelError, match="402"):
        make(s)("s", [], [])
    assert len(s.seen) == 1


@pytest.mark.parametrize("bad", ["not json", {}, {"choices": []}, {"choices": [{}]}, {"choices": None}])
def test_odd_answers_are_contained(bad):
    assert loop.run(ctx(), make(Service(bad)))["status"] == "failed"


def test_cut_off_answer_is_an_error_not_an_empty_result():
    with pytest.raises(M.ModelError, match="cut off"):
        make(Service(answer(finish="length")))("s", [], [])


def test_broken_arguments_come_back_as_a_tool_error():
    s = Service(answer(("describe_change", "{broken")), answer(("describe_change", "[1]")), answer(("nothing_to_add", {"reason": "x"})))
    assert loop.run(ctx(), make(s))["status"] == "nothing"
    assert "error" in s.seen[1]["messages"][-1]["content"] and "error" in s.seen[2]["messages"][-1]["content"]


def test_cost_limit_stops_the_run():
    s = Service(answer(("past_cases", {"drive": 0})))
    res = loop.run(ctx(), make(s, max_cost_usd=0.0005))
    assert res["status"] == "failed" and "cost limit" in res["reason"] and len(s.seen) <= 3


def test_a_local_model_needs_no_key():
    s = Service(answer(("nothing_to_add", {"reason": "x"})))
    M.ChatModel(conf(s.url), None)("s", [{"role": "user", "text": "x"}, {"role": "assistant", "reply": Reply([Call("a", "b", {})], raw={"role": "assistant", "content": ""})}], [])
    assert "Authorization" not in s.heads[0]


def test_an_answer_broken_on_the_way_is_asked_again():
    s = Service((200, "half", {"Content-Length": "999"}), answer(("nothing_to_add", {"reason": "x"})))
    assert make(s)("s", [], []).calls[0].name == "nothing_to_add" and len(s.seen) == 2
