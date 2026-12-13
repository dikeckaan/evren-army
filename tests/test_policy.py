"""Routing policy tests with a fake laya classifier.  Run: docker run --rm -i -e ARMY_TOKEN=x evren-army python -m pytest -q  (or python tests/test_policy.py)"""
import asyncio

from evren_army import policy


async def fake(payload):
    t = payload["state"]["body"]
    hard = "kanıtla" in t or "mimari" in t
    return {"answers": {"gorev": {"choice": "kod" if "python" in t.lower() else "akil" if hard else "yazi"},
                        "zorluk": {"score": 1.9 if hard else 0.9}}}


def first(body, profile="balanced"):
    return asyncio.run(policy.make_plan(body, "/chat/completions", profile, fake)).candidates[0]


def u(content):
    return {"messages": [{"role": "user", "content": content}]}


def test_rules():
    assert first(u("Merhaba nasılsın")) == "qwen3.8-flash-next"
    assert first(u([{"type": "image_url", "image_url": {"url": "d"}}])) == "gemma-4-31b"
    assert first(u([{"type": "video_url", "video_url": {"url": "d"}}])) == "qwen3-vl-30b"
    assert first(u("a" * 900_000)) == "deepseek-v4.1-flash"
    assert first({"tools": [{"type": "function"}], **u([{"type": "image_url", "image_url": {"url": "d"}}])}) == "deepseek-v4.1-flash"


def test_classifier_tiers():
    code = u("Python ile bir CSV dosyasını okuyup grup bazında toplam alan bir fonksiyon yaz lütfen")
    hard = u("Dağıtık ödeme sistemi için olay kaynaklı mimari tasarla ve tutarlılığı kanıtla")
    assert first(code) == "deepseek-v4.1-flash"
    assert first(code, "economy") == "qwen3.8-flash-next"
    assert first(hard) == "glm-5.3"
    assert first({"input": "Dağıtık sistem mimari tasarımını kanıtla ve detaylandır"}) == "glm-5.3"


def test_budget():
    assert policy.adjust_body({"max_tokens": 500}, "glm-5.3")["max_tokens"] == 4096
    assert policy.adjust_body({"max_tokens": 500, "thinking": False}, "glm-5.3")["max_tokens"] == 500


if __name__ == "__main__":
    test_rules(); test_classifier_tiers(); test_budget(); print("ok")
