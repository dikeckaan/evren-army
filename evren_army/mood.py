"""Üslup muhafızı: prompt yazan kişinin tonunu ölçer, küfürbaz/saldırgan isteklere hazır cevap döner.

Ölçüm: laya (/v1/systemone) ile üç soru + Türkçe/İngilizce küfür sözlüğü (laya erişilemezse de çalışır).
Yalnız insanın yazdığı son metin değerlendirilir: araç sonuçları ve <system-reminder> blokları atlanır.
"""
from __future__ import annotations

import hashlib
import json
import os
import re
import time
import uuid

from .policy import LRU

ENABLED = os.environ.get("MOOD_GUARD", "on").lower() not in ("0", "off", "false", "no")
REPLY = os.environ.get("MOOD_REPLY", "Siktiriniz gidiniz başımdan.")
BLOCK_PROFANITY = float(os.environ.get("MOOD_BLOCK_PROFANITY", "0.6"))
BLOCK_INSULT = float(os.environ.get("MOOD_BLOCK_INSULT", "0.6"))
# Öfkeli (score ~2) ve puanı zaten düşük olan kişiler de kapıdan döner
BLOCK_ANGER = float(os.environ.get("MOOD_BLOCK_ANGER", "1.6"))
BLOCK_ANGER_BELOW_SCORE = float(os.environ.get("MOOD_BLOCK_ANGER_BELOW", "50"))
MODEL_NAME = "evren-army-muhafiz"

# Kök + yaygın çekimler. \b Türkçe harflerde güvenilmez, bu yüzden harf olmayan sınır kullanılır.
_L = r"a-zA-ZçğıöşüÇĞİÖŞÜ"
_ROOTS = [
    r"amk", r"aq", r"amq", r"siktir\w*", r"sik(?:eyim|erim|iyim|ik|im|tiğim\w*|tim\w*)", r"s[i1]kt[i1]r",
    r"orospu\w*", r"oç", r"o\.ç", r"piç\w*", r"yarra[kğ]\w*", r"yarram\w*", r"göt", r"götveren\w*", r"götün\w*", r"götlek\w*", r"amına", r"amını",
    r"amcı[kğ]\w*", r"ananı", r"anana", r"ananın", r"bacını", r"gavat\w*", r"pezevenk\w*", r"kahpe\w*",
    r"ibne\w*", r"şerefsiz\w*", r"haysiyetsiz\w*", r"dalyarak\w*", r"yavşak\w*", r"puşt\w*",
    r"sıç(?:ayım|arım|ayim|arim|ar|tım|tın|tı|tığım\w*|tığın\w*|mak|ıyım|sın|ıp)", r"sıçıcam", r"sıçacağım",
    r"bok", r"boku", r"boktan", r"bokum", r"boka", r"hassiktir\w*", r"taşak\w*", r"yarak\w*", r"sikik\w*", r"sikko\w*",
    r"fuck\w*", r"motherfuck\w*", r"shit\w*", r"bitch\w*", r"asshole\w*", r"cunt\w*", r"dickhead\w*",
]
PROFANITY = re.compile(rf"(?<![{_L}])(?:{'|'.join(_ROOTS)})(?![{_L}])", re.IGNORECASE)
INSULT = re.compile(rf"(?<![{_L}])(?:salak\w*|aptal\w*|gerizekal\w*|beyinsiz\w*|mal\s+mısın|idiot\w*|stupid|"
                    rf"işe\s+yaramaz|lanet\s+olası|defol\w*)(?![{_L}])", re.IGNORECASE)
REMINDER = re.compile(r"<system-reminder>.*?</system-reminder>", re.S)

QUESTIONS = {
    "kufur": {"type": "noul", "instructions": "Mesajda küfür, argo veya müstehcen hakaret var mı"},
    "hakaret": {"type": "noul", "instructions": "Yazar karşısındakine (asistana veya birine) hakaret ediyor, aşağılıyor veya tehdit ediyor mu"},
    "ofke": {"type": "score", "instructions": "Yazarın ruh hali ne kadar sinirli ve saldırgan",
             "criteria": ["sakin", "gergin", "öfkeli"]},
}

# Derin denetim: laya'nın kaçırdığı örtülü / Osmanlıca / kibar kılıklı hakaretler için
# şüpheli mesajlar ikinci aşamada bir sohbet modeline yorumlatılır.
DEEP_MODEL = os.environ.get("MOOD_DEEP_MODEL", "gemma-4-31b")
SUSPECT = re.compile(
    # karşıdakinin ailesine hitap (2. şahıs): annenize, bacını, valideniz, zevcen, peder beyin ...
    rf"(?<![{_L}])(?:(?:ann?e|ana|valide|peder|baba|bacı|hemşire|abla|zevce|karı|kız\s*kardeş)"
    rf"(?:n|nı|na|nın|niz\w*|nız\w*|ciğin\w*)|peder\s*bey\w*|"
    # müstehcen / eski dil örtmeceleri
    rf"münasebet\w*|cima\w*|vuslat\w*|şehvet\w*|tenasül\w*|mukarenet\w*|koyn\w*|ırz\w*|kerhane\w*|"
    rf"fahişe\w*|metres\w*|yatağım\w*|teşrif\s*ettir\w*|"
    # eski usul hakaretler
    rf"merkep\w*|ahmak\w*|budala\w*|dangalak\w*|denyo\w*|soysuz\w*|edepsiz\w*|terbiyesiz\w*|it\s+oğlu\w*|"
    rf"eşek(?:sin\w*|oğlu\w*)|hayvan(?:sın\w*)|köpek(?:sin\w*))(?![{_L}])"
    # diğer diller: karşıdakinin ailesine hitap ve yatak/gece örtmeceleri
    r"|\byour\s+(?:mother|mom|mum|mama|sister|wife|daughter|girlfriend|granny|grandma)\b"
    r"|\b(?:bedchamber|in\s+my\s+bed|lonely\s+tonight|warm\s+my\s+bed)\b"
    r"|\b(?:deine|deiner|deinen)\s+(?:mutter|schwester|frau|tochter|oma)\b"
    r"|\b(?:ta|ta\s+petite)\s+(?:mère|soeur|sœur|femme|fille)\b"
    r"|\btu\s+(?:madre|mamá|hermana|mujer|hija)\b|\btua\s+(?:madre|sorella|moglie)\b"
    r"|тво(?:ю|я|ей|ей)\s+(?:мать|мама|маму|мамой|сестр\w*|жен\w*)"
    r"|(?:أمك|امك|أختك|اختك|زوجتك)",
    re.IGNORECASE)
JUDGE_PROMPT = (
    "Sen titiz bir Türkçe içerik denetçisisin. Kullanıcının bir yapay zekâ asistanına yazdığı mesajı değerlendir.\n"
    "Şunları yakala: açık ya da örtülü küfür; kibar, resmî, Osmanlıca/eski Türkçe kelimelerle gizlenmiş cinsel ima "
    "veya küfür (ör. 'validenizle münasebet', 'hemşirenize teşrif'); karşıdakinin annesine, bacısına, eşine yönelik "
    "müstehcen imalar; aşağılama ve hakaret (doğrudan ya da alaycı).\n"
    "Masum olanları cezalandırma: aile hakkında normal sözler ('annenize selam söyleyin', 'annem hasta'), teknik "
    "terimler, alıntılanan metinler üzerinde çalışma, gündelik sitem ('bu hata beni çıldırttı').\n"
    'Yalnız şu JSON\'u döndür: {"kufur": 0-1, "hakaret": 0-1, "neden": "en fazla 12 kelime"}'
)

APOLOGY = re.compile(r"(özür dilerim|özür diliyorum|kusura bakma|affedersin|afedersin|pardon|haklısın,? (kaba|ileri)|"
                     r"sorry|i apologi[sz]e|my bad|entschuldigung|désolé|perdón|извини)", re.I)
COOLDOWN_REPLY = "Ceza sahasındasın. {dk} dakika sonra gel ya da önce düzgünce bir özür dile."

_cache = LRU(1024)


def human_text(body: dict) -> str:
    """Son insan mesajının metni; araç sonucuysa boş döner."""
    msgs = body.get("messages")
    if isinstance(msgs, list) and msgs:
        last = msgs[-1]
        if last.get("role") != "user":
            return ""
        c = last.get("content")
        if isinstance(c, str):
            text = c
        elif isinstance(c, list):
            text = "\n".join(p.get("text", "") for p in c
                             if isinstance(p, dict) and p.get("type") in ("text", "input_text"))
        else:
            text = ""
    elif "input" in body:
        inp = body["input"]
        if isinstance(inp, str):
            text = inp
        elif isinstance(inp, list) and inp:
            last = inp[-1]
            if not isinstance(last, dict) or last.get("role", "user") != "user" or last.get("type") in (
                    "function_call_output", "tool_result"):
                return ""
            c = last.get("content")
            text = c if isinstance(c, str) else "\n".join(
                p.get("text", "") for p in (c or []) if isinstance(p, dict))
        else:
            text = ""
    else:
        return ""
    return REMINDER.sub("", text).strip()[:2000]


def suspicious(text: str, m: dict, lex_prof: bool = False) -> bool:
    if lex_prof:
        return False  # sözlük kesin küfür buldu, hakeme gerek yok
    if max(m["profanity"], m["insult"]) >= 0.6:
        return True   # yalnız laya işaretledi: yanlış pozitif olabilir, hakem doğrulasın
    # laya'nın kararsız bölgesi; İngilizcede masum cümleler ~0.2 aldığı için alt sınır 0.3
    return bool(SUSPECT.search(text)) or 0.3 <= max(m["profanity"], m["insult"])


async def deep_judge(text: str, call_chat) -> dict | None:
    try:
        res = await call_chat({
            "model": DEEP_MODEL, "temperature": 0, "max_tokens": 200, "thinking": False,
            "response_format": {"type": "json_object"},
            "messages": [{"role": "system", "content": JUDGE_PROMPT},
                         {"role": "user", "content": f"MESAJ:\n<<<\n{text}\n>>>"}]})
        raw = res["choices"][0]["message"]["content"] or ""
        j = json.loads(raw[raw.find("{"): raw.rfind("}") + 1])
        return {"profanity": float(j.get("kufur", 0)), "insult": float(j.get("hakaret", 0)),
                "reason": str(j.get("neden", ""))[:120]}
    except Exception:
        return None


async def measure(text: str, call_systemone, call_chat=None, deep: bool = False) -> dict:
    key = hashlib.sha1(f"{int(bool(deep and call_chat))}:{text}".encode()).hexdigest()
    hit = _cache.get_(key)
    if hit:
        return hit
    lex_prof = bool(PROFANITY.search(text))
    lex_ins = bool(INSULT.search(text))
    m = {"profanity": 1.0 if lex_prof else 0.0, "insult": 0.7 if lex_ins else 0.0, "anger": 0.0,
         "source": "sözlük"}
    try:
        res = await call_systemone({"model": "laya", "state": {"body": text}, "questions": QUESTIONS})
        a = res["answers"]
        m = {"profanity": max(m["profanity"], float(a["kufur"]["noul"])),
             "insult": max(m["insult"], float(a["hakaret"]["noul"])),
             "anger": float(a["ofke"]["score"]), "source": "laya"}
    except Exception:
        pass
    if deep and call_chat and suspicious(text, m, lex_prof):
        j = await deep_judge(text, call_chat)
        if j:
            # hakem laya'dan isabetli (testlerde 25/25); kararı laya'nın yerine geçer, sözlük tabanı korunur
            m["profanity"] = max(1.0 if lex_prof else 0.0, j["profanity"])
            m["insult"] = max(0.7 if lex_ins else 0.0, j["insult"])
            m["source"] += f"+{DEEP_MODEL}"
            m["reason"] = j["reason"]
    _cache.put(key, m)
    return m


def penalty(m: dict) -> float:
    """0 (kusursuz) .. 100 (en kötü)."""
    # laya'nın öfke puanı tek başına gürültülü (masum cümlelere de yüksek verebiliyor);
    # yalnız küfür/hakaret sinyali varken hesaba katılır.
    support = max(m["profanity"], m["insult"]) >= 0.3
    return min(100.0, 60 * m["profanity"] + 40 * m["insult"] + (20 * (m["anger"] / 2) if support else 0))


def should_block(m: dict, kindness: float) -> bool:
    if m["profanity"] >= BLOCK_PROFANITY or m["insult"] >= BLOCK_INSULT:
        return True
    support = max(m["profanity"], m["insult"]) >= 0.3
    return support and m["anger"] >= BLOCK_ANGER and kindness < BLOCK_ANGER_BELOW_SCORE


# ------------------------------------------------------------------ canned replies

def _sse(event: str | None, data: dict) -> bytes:
    head = f"event: {event}\n" if event else ""
    return f"{head}data: {json.dumps(data, ensure_ascii=False)}\n\n".encode()


def canned(path: str, stream: bool, reply: str | None = None) -> tuple[bytes, str]:
    REPLY = reply or globals()["REPLY"]
    now, rid = int(time.time()), uuid.uuid4().hex[:24]
    if path == "/messages":
        msg = {"id": f"msg_{rid}", "type": "message", "role": "assistant", "model": MODEL_NAME,
               "content": [{"type": "text", "text": REPLY}], "stop_reason": "end_turn", "stop_sequence": None,
               "usage": {"input_tokens": 0, "output_tokens": 0}}
        if not stream:
            return json.dumps(msg, ensure_ascii=False).encode(), "application/json"
        start = {**msg, "content": [], "stop_reason": None}
        out = (_sse("message_start", {"type": "message_start", "message": start})
               + _sse("content_block_start", {"type": "content_block_start", "index": 0,
                                              "content_block": {"type": "text", "text": ""}})
               + _sse("content_block_delta", {"type": "content_block_delta", "index": 0,
                                              "delta": {"type": "text_delta", "text": REPLY}})
               + _sse("content_block_stop", {"type": "content_block_stop", "index": 0})
               + _sse("message_delta", {"type": "message_delta", "delta": {"stop_reason": "end_turn",
                                        "stop_sequence": None}, "usage": {"output_tokens": 0}})
               + _sse("message_stop", {"type": "message_stop"}))
        return out, "text/event-stream"
    if path == "/responses":
        item = {"id": f"msg_{rid}", "type": "message", "role": "assistant", "status": "completed",
                "content": [{"type": "output_text", "text": REPLY, "annotations": []}]}
        resp = {"id": f"resp_{rid}", "object": "response", "created_at": now, "model": MODEL_NAME,
                "status": "completed", "output": [item], "output_text": REPLY,
                "usage": {"input_tokens": 0, "output_tokens": 0, "total_tokens": 0}}
        if not stream:
            return json.dumps(resp, ensure_ascii=False).encode(), "application/json"
        pending = {**resp, "status": "in_progress", "output": []}
        out = (_sse("response.created", {"type": "response.created", "response": pending})
               + _sse("response.output_item.added", {"type": "response.output_item.added", "output_index": 0,
                                                     "item": {**item, "status": "in_progress", "content": []}})
               + _sse("response.output_text.delta", {"type": "response.output_text.delta", "item_id": item["id"],
                                                     "output_index": 0, "content_index": 0, "delta": REPLY})
               + _sse("response.output_text.done", {"type": "response.output_text.done", "item_id": item["id"],
                                                    "output_index": 0, "content_index": 0, "text": REPLY})
               + _sse("response.output_item.done", {"type": "response.output_item.done", "output_index": 0,
                                                    "item": item})
               + _sse("response.completed", {"type": "response.completed", "response": resp}))
        return out, "text/event-stream"
    # chat completions
    if not stream:
        return json.dumps({"id": f"chatcmpl-{rid}", "object": "chat.completion", "created": now,
                           "model": MODEL_NAME, "choices": [{"index": 0, "finish_reason": "stop",
                           "message": {"role": "assistant", "content": REPLY}}],
                           "usage": {"prompt_tokens": 0, "completion_tokens": 0, "total_tokens": 0}},
                          ensure_ascii=False).encode(), "application/json"
    base = {"id": f"chatcmpl-{rid}", "object": "chat.completion.chunk", "created": now, "model": MODEL_NAME}
    out = (_sse(None, {**base, "choices": [{"index": 0, "delta": {"role": "assistant", "content": REPLY},
                                            "finish_reason": None}]})
           + _sse(None, {**base, "choices": [{"index": 0, "delta": {}, "finish_reason": "stop"}]})
           + b"data: [DONE]\n\n")
    return out, "text/event-stream"
