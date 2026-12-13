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

# --- güvenlik
check("yol: çift eğik çizgi normalleşir", _r.normalize_upstream("chat//completions") == "/chat/completions")
check("yol: ./ normalleşir", _r.normalize_upstream("./chat/completions") == "/chat/completions")
check("yol: ../ /v1 dışına çıkamaz", _r.normalize_upstream("../../internal/chat") == "/internal/chat")
check("yol: ters eğik çizgi reddedilir", _r.normalize_upstream("chat\\completions") is None)

import asyncio  # noqa: E402
from pathlib import Path  # noqa: E402
from evren_army.mcp import common as _c  # noqa: E402


def _blocked(url):
    try:
        asyncio.run(_c.check_url(url))
        return False
    except _c.EvrenError:
        return True


for _u in ["http://127.0.0.1/", "http://localhost:8790/", "http://169.254.169.254/latest/", "http://10.0.0.5/",
           "http://[::1]/", "http://[::ffff:127.0.0.1]/", "file:///etc/passwd", "gopher://x/", "http://user:pw@example.com/"]:
    check(f"ssrf engellenir: {_u}", _blocked(_u))

_c.DATA = Path(tempfile.mkdtemp())
_c.INBOX, _c.OUT = _c.DATA / "inbox", _c.DATA / "out"
for _d in (_c.INBOX, _c.OUT / "u7", _c.OUT / "u8"):
    _d.mkdir(parents=True)
(_c.DATA / "army.db").write_text("x")
(_c.INBOX / "a.txt").write_text("x")
(_c.INBOX / ".gizli").write_text("x")
(_c.OUT / "u7" / "r.md").write_text("x")
(_c.OUT / "u8" / "r.md").write_text("x")


def _can(p, sp):
    tok = _c.CALLER_SPACE.set(sp)
    try:
        _c._safe_path(p)
        return True
    except _c.EvrenError:
        return False
    finally:
        _c.CALLER_SPACE.reset(tok)


check("dosya: veritabanı okunamaz", not _can("army.db", "u7"))
check("dosya: ../ ile kaçılamaz", not _can("inbox/../army.db", "u7"))
check("dosya: gizli dosya okunamaz", not _can("inbox/.gizli", "u7"))
check("dosya: inbox okunur", _can("inbox/a.txt", "u7"))
check("dosya: kendi çıktısı okunur", _can("out/u7/r.md", "u7"))
check("dosya: başkasının çıktısı okunamaz", not _can("out/u8/r.md", "u7"))
check("dosya: yönetici veritabanını da okuyamaz", not _can("army.db", ""))

# --- yardım masası ve README güncel mi (kod tek kaynak)
import re as _re  # noqa: E402
_sq = yardim.live_squads()
_n_sq, _n_tl = yardim.live_counts()
_readme_txt = (Path(__file__).resolve().parent.parent / "README.md").read_text(encoding="utf-8")
_counts = {(int(a), int(b)) for a, b in _re.findall(r"\b(\d+) birlik(?:te)?(?:,| ve)? (?:toplam )?(\d+) araç", _readme_txt)}
check(f"README sayıları canlı ({_n_sq} birlik, {_n_tl} araç): {sorted(_counts)}", _counts == {(_n_sq, _n_tl)})
_missing = [t.name for _, ts in _sq.values() for t in ts if f"`{t.name}`" not in _readme_txt]
check(f"README her aracı listeliyor (eksik: {_missing})", not _missing)
check("yardım: README'deki eski sayı ezilir",
      yardim.COUNT_RE.sub(lambda m: f"{_n_sq} birlik{m.group(1)}{_n_tl} araç", "6 birlikte toplam 22 araç")
      == f"{_n_sq} birlikte toplam {_n_tl} araç")
check("yardım: katalog canlı sayıyı söylüyor", f"{_n_sq} birlik, {_n_tl} araç" in yardim._catalog())

# --- komuta (sözlü yönetim)
from evren_army import komuta as _k  # noqa: E402

_cu, _ctok = auth.create_user("t", "komuta-hedef", note="ekip", safe_mode=1)
check("oluştururken ek alanlar uygulanır", _cu["safe_mode"] == 1)
_cp = auth.authenticate(_ctok)
check("komuta: normal kişi yetkisiz", not _cp.can_command)
auth.update_user("panel", _cu["id"], {"commander": 1})
check("komuta: panelden verilen yetki çalışır", auth.authenticate(_ctok).can_command)
auth.update_user("panel", _cu["id"], {"commander": 0})
check("komuta: komuta aracı yetki veremez", auth.update_user("x", _cu["id"], {"commander": 1}, auth.COMMAND_EDITABLE)["commander"] == 0)
try:
    _k._norm_fields({"commander": 1})
    check("komuta: alan normalleştirme yetki alanını reddeder", False)
except _k.KomutaError:
    check("komuta: alan normalleştirme yetki alanını reddeder", True)
check("komuta: kişi kısmi adla bulunur", _k.find_user("hedef")["name"] == "komuta-hedef")
_mt, _sec = _k.mask_secrets("anahtarı army_kaan_" + "A" * 30 + " yap")
check("komuta: gizli değer modele gitmez", "army_kaan_" not in _mt and len(_sec) == 1)
check("komuta: gizli değer geri konur", _k._unmask({"a": _mt}, _sec)["a"].count("A" * 30) == 1)
check("komuta: plan sohbetten okunur", _k.extract_plan("x" + _k.plan_block([{"op": "kisi_sil", "args": {"kisi": "a"}}]))[0]["op"] == "kisi_sil")


async def _fake(plan):
    async def llm(system, user):
        return __import__("json").dumps({"plan": plan, "ozet": "test"})
    return llm

_r1 = asyncio.run(_k.command("sil", "komuta:t", asyncio.run(_fake([{"op": "kisi_sil", "args": {"kisi": "komuta-hedef"}}]))))
check("komuta: silme onaysız uygulanmaz", _r1.pending and _k.find_user("komuta-hedef"))
_r2 = asyncio.run(_k.command("limit", "komuta:t", asyncio.run(_fake([{"op": "kisi_guncelle", "args": {"kisi": "komuta-hedef", "alanlar": {"daily_tokens": "500.000", "allowed_squads": ["ofis", "kasif"]}}}]))))
_u2 = _k.find_user("komuta-hedef")
check("komuta: güncelleme uygulanır", _u2["daily_tokens"] == 500000 and _u2["allowed_squads"] == "ofis,kasif")
_r3 = asyncio.run(_k.command("yetki ver", "komuta:t", asyncio.run(_fake([{"op": "kisi_guncelle", "args": {"kisi": "komuta-hedef", "alanlar": {"commander": 1}}}]))))
check("komuta: plan yoluyla da yetki verilemez", "panelden" in _r3.text and not _k.find_user("komuta-hedef")["commander"])
_r4 = asyncio.run(_k.command("x", "komuta:t", asyncio.run(_fake([{"op": "os_system", "args": {}}]))))
check("komuta: bilinmeyen işlem çalışmaz", "bilinmeyen" in _r4.text)
asyncio.run(_k.execute([{"op": "kisi_sil", "args": {"kisi": "komuta-hedef"}}], "komuta:t"))
check("komuta: onaylı silme uygulanır", all(u["name"] != "komuta-hedef" for u in auth.list_users()))
check("komuta: denetim kaydına yazılır", any(a["actor"] == "komuta:t" for a in auth.audit_log(20)))

# --- /ordu: komuta araçları yetkiye göre görünür
from evren_army.mcp import run as _run  # noqa: E402
from evren_army.mcp.common import CALLER_COMMAND as _CC  # noqa: E402

_ordu = _run.build("ordu")


async def _names(flag):
    tk = _CC.set(flag)
    try:
        return {t.name for t in await _ordu.list_tools()}
    finally:
        _CC.reset(tk)

_n_no, _n_yes = asyncio.run(_names(False)), asyncio.run(_names(True))
check("ordu: yetkisiz komuta araçlarını görmez", "komut" not in _n_no and "kisi_sil" not in _n_no and len(_n_no) == 78)
check("ordu: yetkili komuta araçlarını görür", {"komut", "kisi_sil", "kisiler"} <= _n_yes and len(_n_yes) == 98)

# --- süreli indirme linkleri
from evren_army.mcp import common as _cm  # noqa: E402
_dlf = _cm.out_path("dl-test", "mp4"); _dlf.write_bytes(b"x")
_lk = _cm.download_link(_dlf)["link"]
_e, _sg, _rl = _lk.split("/dl/", 1)[1].split("/", 2)
check("indirme: geçerli imza dosyayı verir", _cm.resolve_download(_e, _sg, _rl) == _dlf.resolve())
check("indirme: bozuk imza reddedilir", _cm.resolve_download(_e, "0" * 40, _rl) is None)
check("indirme: başka dosyaya yönlendirilemez", _cm.resolve_download(_e, _sg, "../army.db") is None)
check("indirme: süresi dolan link reddedilir", _cm.resolve_download("1000", _cm._dl_sig(_rl, 1000), _rl) is None)
check("indirme: imzalı ama süre değiştirilmiş link reddedilir", _cm.resolve_download(str(int(_e) + 99999), _sg, _rl) is None)
_ra = logging.getLogger("httpx").level if (logging := __import__("logging")) else 0
check("loglar: httpx tam URL yazmaz", _ra >= logging.WARNING)

# --- dayanıklı istemci ve tipli soru normalleştirme
from evren_army.mcp.squads import _norm_questions  # noqa: E402
_nq = _norm_questions({"iade": "İade istiyor mu?", "birim": {"criteria": {"a": "x"}}, "acil": ["düşük", "yüksek"]})
check("decide: düz metin soru noul olur", _nq["iade"] == {"type": "noul", "instructions": "İade istiyor mu?"})
check("decide: criteria dict -> choice, liste -> score", _nq["birim"]["type"] == "choice" and _nq["acil"]["type"] == "score")
_txt = {"model": "glm-5.3", "messages": [{"role": "user", "content": "x"}]}
_img = {"model": "gemma-4-31b", "messages": [{"role": "user", "content": [{"type": "image_url", "image_url": {"url": "d"}}]}]}
_vid = {"model": "qwen3-vl-30b", "messages": [{"role": "user", "content": [{"type": "video_url", "video_url": {"url": "d"}}]}]}
check("yedek model: metin", _cm._alt_model(_txt, {"glm-5.3"}) == "deepseek-v4.1-flash")
check("yedek model: görsel görsel modele gider", _cm._alt_model(_img, {"gemma-4-31b"}) == "qwen3-vl-30b")
check("yedek model: video ve sanal model değişmez", _cm._alt_model(_vid, set()) is None and _cm._alt_model({"model": "evren-router"}, set()) is None)


async def _transport_test():
    calls = []

    class Fake(httpx.AsyncBaseTransport):
        async def handle_async_request(self, req):
            b = __import__("json").loads(req.content)
            calls.append(b["model"])
            if len(calls) < 3:
                return httpx.Response(503, json={"error": {"code": "model_capacity"}}, headers={"retry-after": "0"})
            return httpx.Response(200, json={"ok": b["model"]})
    orig = _cm.asyncio.sleep
    _cm.asyncio.sleep = lambda *_a, **_k: orig(0)
    try:
        async with httpx.AsyncClient(transport=_cm.ResilientTransport(Fake()), base_url="http://x") as c:
            r = await c.post("/v1/chat/completions", json=_txt)
    finally:
        _cm.asyncio.sleep = orig
    return r, calls

import httpx  # noqa: E402
_tr, _tc = asyncio.run(_transport_test())
check("dayanıklı istemci: 503'te tekrar dener ve yedek modele geçer", _tr.status_code == 200 and _tc[0] == "glm-5.3" and _tc[-1] == "deepseek-v4.1-flash")

sys.exit(0 if ok else 1)

