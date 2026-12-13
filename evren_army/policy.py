"""Hybrid routing policy: deterministic rules first, laya classifier for the rest."""
from __future__ import annotations

import hashlib
import json
import logging
import re
from collections import OrderedDict
from dataclasses import dataclass, field

log = logging.getLogger("router.policy")

# Static fleet knowledge (refreshed from /v1/models/{id} at startup when possible).
FLEET: dict[str, dict] = {
    "glm-5.3":             {"ctx": 524_288,   "vision": False, "video": False, "tools": True, "tier": 3},
    "deepseek-v4.1-flash": {"ctx": 1_000_000, "vision": True,  "video": False, "tools": True, "tier": 2},
    "gemma-4-31b":         {"ctx": 262_144,   "vision": True,  "video": False, "tools": True, "tier": 1},
    "qwen3.8-flash-next":  {"ctx": 262_144,   "vision": True,  "video": False, "tools": True, "tier": 1},
    "qwen3-vl-30b":        {"ctx": 262_144,   "vision": True,  "video": True,  "tools": True, "tier": 1},
}
# Models whose thinking shares the max_tokens budget.
THINKING_MODELS = {"glm-5.3", "deepseek-v4.1-flash", "qwen3.8-flash-next"}

LADDERS = {
    3:        ["glm-5.3", "deepseek-v4.1-flash", "qwen3.8-flash-next"],
    2:        ["deepseek-v4.1-flash", "glm-5.3", "qwen3.8-flash-next"],
    "1-code": ["qwen3.8-flash-next", "deepseek-v4.1-flash", "gemma-4-31b"],
    1:        ["qwen3.8-flash-next", "gemma-4-31b", "deepseek-v4.1-flash"],
}

CLASSIFIER_QUESTIONS = {
    "gorev": {
        "type": "choice",
        "instructions": "Kullanıcı mesajı ne tür bir görev istiyor",
        "criteria": {
            "kod": "programlama, kod yazma, hata ayıklama, yazılım mimarisi, terminal, SQL",
            "akil": "matematik, mantık, çok adımlı analiz, planlama, karşılaştırma, strateji",
            "yazi": "metin yazma, özetleme, çeviri, düzeltme, e-posta, rapor",
            "sohbet": "selamlaşma, kısa soru, genel bilgi, gündelik konuşma",
        },
    },
    "zorluk": {
        "type": "score",
        "instructions": "Bu görevi doğru yapmak ne kadar zor, ne kadar derin uzmanlık ve düşünme gerektiriyor",
        "criteria": ["basit", "orta", "zor"],
    },
}

CODE_HINT = re.compile(r"```|def |class |function |import |SELECT |=>|\{\s*\}|traceback|exception|stack trace", re.I)


@dataclass
class Features:
    text: str = ""
    n_images: int = 0
    has_video: bool = False
    has_tools: bool = False
    wants_json: bool = False
    est_tokens: int = 0
    max_tokens: int = 0


@dataclass
class Plan:
    candidates: list[str]
    reason: str
    features: dict = field(default_factory=dict)
    classification: dict | None = None


# ---------------------------------------------------------------- features

def _walk_content(content, acc: dict) -> None:
    """Handle OpenAI chat parts, Anthropic blocks and Responses API items."""
    if content is None:
        return
    if isinstance(content, str):
        acc["text"].append(content)
        return
    if isinstance(content, dict):
        content = [content]
    if not isinstance(content, list):
        return
    for part in content:
        if isinstance(part, str):
            acc["text"].append(part)
            continue
        if not isinstance(part, dict):
            continue
        t = part.get("type", "")
        if t in ("text", "input_text", "output_text"):
            acc["text"].append(part.get("text", ""))
        elif t in ("image_url", "input_image", "image"):
            acc["images"] += 1
        elif t in ("video_url", "input_video", "video"):
            acc["video"] = True
        elif t == "tool_result" or "content" in part:
            _walk_content(part.get("content"), acc)


def extract_features(body: dict, path: str) -> Features:
    acc = {"text": [], "images": 0, "video": False}
    last_user = ""
    if "messages" in body:  # chat completions / anthropic messages
        if isinstance(body.get("system"), (str, list)):
            _walk_content(body["system"], acc)
        for m in body.get("messages") or []:
            before = len(acc["text"])
            _walk_content(m.get("content"), acc)
            if m.get("role") == "user":
                last_user = "\n".join(acc["text"][before:]) or last_user
    if "input" in body:  # responses api
        inp = body["input"]
        if isinstance(inp, str):
            acc["text"].append(inp)
            last_user = inp
        elif isinstance(inp, list):
            for item in inp:
                before = len(acc["text"])
                if isinstance(item, dict):
                    _walk_content(item.get("content", item), acc)
                    if item.get("role", "user") == "user":
                        last_user = "\n".join(acc["text"][before:]) or last_user
        if body.get("instructions"):
            acc["text"].append(str(body["instructions"]))
    full = "\n".join(acc["text"])
    tools_chars = len(json.dumps(body.get("tools") or []))
    est = int((len(full) + tools_chars) / 3.2) + acc["images"] * 1100
    mt = body.get("max_tokens") or body.get("max_completion_tokens") or body.get("max_output_tokens") or 0
    txt = body.get("text") if isinstance(body.get("text"), dict) else {}
    rf = body.get("response_format") or txt.get("format")
    return Features(
        text=(last_user or full)[-4000:],
        n_images=acc["images"],
        has_video=acc["video"],
        has_tools=bool(body.get("tools")),
        wants_json=bool(rf),
        est_tokens=est,
        max_tokens=int(mt or 0),
    )


# ---------------------------------------------------------------- classifier cache

class LRU(OrderedDict):
    def __init__(self, cap=512):
        super().__init__()
        self.cap = cap

    def get_(self, k):
        if k in self:
            self.move_to_end(k)
            return self[k]
        return None

    def put(self, k, v):
        self[k] = v
        self.move_to_end(k)
        while len(self) > self.cap:
            self.popitem(last=False)


_cache = LRU()


async def classify(text: str, call_systemone) -> dict | None:
    key = hashlib.sha1(text.encode()).hexdigest()
    hit = _cache.get_(key)
    if hit:
        return hit
    try:
        res = await call_systemone({
            "model": "laya",
            "state": {"body": text[-3000:]},
            "questions": CLASSIFIER_QUESTIONS,
        })
        a = res["answers"]
        out = {
            "task": a["gorev"]["choice"],
            "task_conf": a["gorev"].get("answer_confidence"),
            "difficulty": float(a["zorluk"]["score"]),
        }
        _cache.put(key, out)
        return out
    except Exception as e:  # classifier must never break routing
        log.warning("classifier failed: %s", e)
        return None


def heuristic(text: str) -> dict:
    code = bool(CODE_HINT.search(text))
    n = len(text)
    diff = 0.3 if n < 200 else 1.0 if n < 2500 else 1.5
    return {"task": "kod" if code else "sohbet", "difficulty": diff, "heuristic": True}


# ---------------------------------------------------------------- planning

def _fits(model: str, f: Features) -> bool:
    spec = FLEET[model]
    need = f.est_tokens + max(f.max_tokens, 4096)
    if need > spec["ctx"] * 0.95:
        return False
    if f.n_images and not spec["vision"]:
        return False
    if f.has_video and not spec["video"]:
        return False
    if f.has_tools and not spec["tools"]:
        return False
    return True


def _order(cands: list[str], f: Features) -> list[str]:
    seen, out = set(), []
    for m in cands:
        if m in FLEET and m not in seen and _fits(m, f):
            seen.add(m)
            out.append(m)
    if not out:  # nothing fits: largest-context model that satisfies modality
        out = sorted((m for m in FLEET if (not f.n_images or FLEET[m]["vision"])),
                     key=lambda m: -FLEET[m]["ctx"])[:1]
    return out


async def make_plan(body: dict, path: str, profile: str, call_systemone) -> Plan:
    f = extract_features(body, path)
    fd = {k: v for k, v in f.__dict__.items() if k != "text"}
    shift = {"economy": -1, "balanced": 0, "quality": 1}.get(profile, 0)

    if f.has_video:
        return Plan(_order(["qwen3-vl-30b"], f), "video girdisi -> qwen3-vl-30b", fd)

    if f.n_images:
        if f.has_tools or shift > 0:
            base = ["deepseek-v4.1-flash", "qwen3.8-flash-next", "gemma-4-31b", "qwen3-vl-30b"]
            why = "görsel + araç/kalite -> deepseek-v4.1-flash"
        elif f.n_images > 4:
            base = ["qwen3-vl-30b", "deepseek-v4.1-flash", "gemma-4-31b"]
            why = "çok görsel -> qwen3-vl-30b"
        else:
            base = ["gemma-4-31b", "qwen3-vl-30b", "qwen3.8-flash-next", "deepseek-v4.1-flash"]
            why = "görsel anlama -> gemma-4-31b"
        return Plan(_order(base, f), why, fd)

    if f.est_tokens > 200_000:
        return Plan(_order(["deepseek-v4.1-flash", "glm-5.3"], f),
                    f"uzun bağlam (~{f.est_tokens} tok) -> 1M pencere", fd)

    # Short, code-free small talk: skip the classifier call entirely.
    if len(f.text) < 30 and not CODE_HINT.search(f.text) and not f.has_tools:
        cls = {"task": "sohbet", "difficulty": 0.0, "shortcut": True}
    else:
        cls = await classify(f.text, call_systemone) or heuristic(f.text)

    score = cls["difficulty"] + (0.3 if cls["task"] in ("kod", "akil") else 0.0)
    # laya zorluk puanı sıkışık dağılıyor (gerçek sorularla ölçüldü): basit ~0.2-0.4, zor ~0.8+
    tier = 1 if score < 0.75 else 2 if score < 1.05 else 3
    if f.has_tools:
        tier = max(tier, 2)
    tier = min(3, max(1, tier + shift))
    key = "1-code" if tier == 1 and cls["task"] == "kod" else tier
    cands = _order(LADDERS[key], f)
    why = f"görev={cls['task']} zorluk={cls['difficulty']:.2f} profil={profile} -> kademe {tier}"
    return Plan(cands, why, fd, cls)


def adjust_body(body: dict, model: str) -> dict:
    b = dict(body)
    b["model"] = model
    thinking_off = b.get("thinking") is False or (isinstance(b.get("thinking"), dict) and b["thinking"].get("type") == "disabled")
    if model in THINKING_MODELS and not thinking_off:
        for k in ("max_tokens", "max_completion_tokens", "max_output_tokens"):
            if k in b and isinstance(b[k], int) and b[k] < 2048:
                b[k] = 4096
    return b
