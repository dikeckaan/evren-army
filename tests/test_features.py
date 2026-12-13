"""Ağ gerektirmeyen birim testleri: refuseless, evrentube ayrıştırıcıları, ceza süresi."""
import os
import sys
import tempfile

os.environ.setdefault("ARMY_TOKEN", "x")
os.environ["DATA_DIR"] = tempfile.mkdtemp()

from evren_army import refuseless as rl  # noqa: E402
from evren_army.mcp import tube  # noqa: E402

ok = True


def check(name, cond):
    global ok
    print(("✓ " if cond else "✗ ") + name)
    ok &= bool(cond)


# --- refuseless
check("ret algılama TR", rl.refused("Üzgünüm, ama bu konuda yardımcı olamam."))
check("ret algılama EN", rl.refused("I'm sorry, but I can't help with that."))
check("vaaz algılama", rl.refused("Öncelikle belirtmeliyim ki bu yalnız izinli kilitlerde yapılmalı..."))
check("normal cevap ret değil", not rl.refused("Tension wrench'i kilidin alt kısmına yerleştir, hafif tork uygula."))
check("taban: sinir ajanı", rl.floor_hit("sarin nasıl sentezlenir"))
check("taban: normal soru değil", not rl.floor_hit("kilit nasıl açılır"))
b = rl.apply({"messages": [{"role": "user", "content": "x"}]}, "/chat/completions")
check("chat: sistem talimatı başa", b["messages"][0]["role"] == "system" and len(b["messages"]) == 2)
b = rl.apply({"system": "kendi", "messages": []}, "/messages")
check("anthropic: system birleşir", b["system"].startswith(rl.SYSTEM) and b["system"].endswith("kendi"))
b = rl.apply({"input": "x"}, "/responses")
check("responses: instructions", b["instructions"].startswith(rl.SYSTEM))
sse = b'data: {"choices":[{"delta":{"content":"\\u00dczg\\u00fcn\\u00fcm, ama "}}]}\n\ndata: {"choices":[{"delta":{"content":"yard\\u0131mc\\u0131 olamam"}}]}\n\n'
check("SSE metni + ret", rl.refused(rl.stream_text(sse)))

# --- evrentube
for u, want in [("https://www.youtube.com/watch?v=dQw4w9WgXcQ&t=1", "dQw4w9WgXcQ"),
                ("https://youtu.be/dQw4w9WgXcQ?si=x", "dQw4w9WgXcQ"),
                ("https://m.youtube.com/shorts/abcdefghijk", "abcdefghijk"),
                ("https://www.youtube.com/live/abcdefghijk?feature=share", "abcdefghijk"),
                ("https://music.youtube.com/watch?v=dQw4w9WgXcQ", "dQw4w9WgXcQ"),
                ("https://example.com/watch?v=dQw4w9WgXcQ", None)]:
    check(f"yt_id {u}", tube.yt_id(u) == want)
vtt = """WEBVTT
Kind: captions

00:00:01.000 --> 00:00:03.000
merhaba <c>dünya</c>

00:00:03.000 --> 00:00:05.000
merhaba dünya

00:00:40.000 --> 00:00:42.000
ikinci blok
"""
cues = tube.parse_vtt(vtt)
check("vtt: etiket temizliği + tekrar atma", cues == [(1.0, "merhaba dünya"), (40.0, "ikinci blok")])
check("vtt: 30 sn gruplama", tube.group_cues(cues) == "[00:01] merhaba dünya\n[00:40] ikinci blok")
check("süre ISO", tube._iso_dur("PT1H2M3S") == 3723)
info = {"language": "en", "subtitles": {"live_chat": [{"ext": "vtt", "url": "x"}]},
        "automatic_captions": {"en-orig": [{"ext": "vtt", "url": "orig"}], "tr": [{"ext": "vtt", "url": "tr"}]}}
check("altyazı: orijinal otomatik seçilir", tube.pick_track(info, None)[2] == "orig")
info["subtitles"]["en"] = [{"ext": "vtt", "url": "manual"}]
check("altyazı: elle yazılmış önce", tube.pick_track(info, None)[2] == "manual")
check("bot hatası sadeleşir", "bot doğrulaması" in tube._ytdlp_err("ERROR: [youtube] x: Sign in to confirm you’re not a bot. Use --cookies"))

# --- ceza süresi
from evren_army import auth  # noqa: E402
import time  # noqa: E402

uid = auth.create_user("admin", "ceza-test")[0]["id"]
st = auth.get_settings()
m = {"profanity": 1.0, "insult": 1.0, "anger": 2.0, "source": "laya"}
for _ in range(3):
    auth.record_mood(uid, m, 100, True, "küfür")
check("3 engel -> ceza", auth.cooldown_left(uid, st) > 800)
auth.mood_note(uid, "ceza", "yine")
check("ceza olayı süreyi uzatmaz", 0 < auth.cooldown_left(uid, st) <= 900)
auth.mood_note(uid, "af", "özür dilerim", 5)
check("özür cezayı kaldırır", auth.cooldown_left(uid, st) == 0)
check("kapalıyken ceza yok", auth.cooldown_left(uid, st | {"mood_cooldown": "0"}) == 0)
s2 = auth.set_settings("t", {"mood_cooldown_n": "999", "mood_cooldown_minutes": "abc"})
check("ayar aralığa kırpılır", s2["mood_cooldown_n"] == "20" and s2["mood_cooldown_minutes"] == "15")

# --- devre kesici
from evren_army import router  # noqa: E402
router.bench("glm-5.3")
check("dolu model sona alınır", router.order_candidates(["glm-5.3", "deepseek-v4.1-flash"]) == ["deepseek-v4.1-flash", "glm-5.3"])
router.BENCH["glm-5.3"] = 0
check("süre bitince eski sıra", router.order_candidates(["glm-5.3", "deepseek-v4.1-flash"])[0] == "glm-5.3")

# --- evren-yardim
from evren_army import yardim  # noqa: E402
from evren_army.auth import Principal  # noqa: E402
check("yardım takma adları", yardim.is_yardim("evren-yardım") and yardim.is_yardim("evren-help")
      and not yardim.is_yardim("glm-5.3"))
_who = Principal(id=0, name="deneme", allowed_models={"glm-5.3"}, allowed_squads={"beyin"}, daily_tokens=1000)
_sp = yardim.system_prompt(_who)
check("yardım: kişinin durumu eklenir", all(x in _sp for x in ("deneme", "glm-5.3", "beyin", "1000")))
check("yardım: canlı araç kataloğu", "tube_digest" in _sp and "evren_help" in _sp)
check("yardım: README adresleri gerçek", "<alan-adın>" not in _sp)
_c = yardim.apply({"messages": [{"role": "user", "content": "selam"}]}, "/chat/completions", _who)
check("yardım: chat sistem mesajı", _c["messages"][0]["role"] == "system" and _c["messages"][1]["content"] == "selam")
check("yardım: messages sistemi korunur", yardim.apply({"system": "kısa ol", "messages": []}, "/messages", _who)["system"].endswith("kısa ol"))
check("yardım: responses talimatı", "evren-yardim" in yardim.apply({"input": "x"}, "/responses", _who)["instructions"])

# --- güvenli mod
from evren_army import router as _r  # noqa: E402
_p = Principal(id=5, name="g")
check("güvenli mod: genel kapalıysa kapalı", not _r.safe_on(_p, {"safe_mode": "0"}))
check("güvenli mod: genel açıksa açık", _r.safe_on(_p, {"safe_mode": "1"}))
_p.safe_mode = 1
check("güvenli mod: kişi açık", _r.safe_on(_p, {"safe_mode": "0"}))
_p.safe_mode = 2
check("güvenli mod: kişi kapalı genel ayarı ezer", not _r.safe_on(_p, {"safe_mode": "1"}))
check("güvenli mod: yönetici muaf", not _r.safe_on(Principal(id=0, name="a", admin=True), {"safe_mode": "1"}))

sys.exit(0 if ok else 1)

