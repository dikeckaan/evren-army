"""evren-yardim: EVREN ordusunun nasıl kullanılacağını anlatan yardım modu (sanal model).

Model adı olarak `evren-yardim` (ya da `evren-yardım`, `evren-help`) verilince router isteğe bir
sistem talimatı ekler. Talimatın içinde şunlar var:
- README (kurulum, bağlama, router, muhafız, EVRENTUBE, refuseless…), gerçek alan adlarıyla,
- MCP araç kataloğu (birlik → araç → açıklama), çalışan koddan otomatik üretilir,
- sık sorulan sorular ve hata kodlarının anlamı,
- soran kişinin kendi durumu: izinli modeller/birlikler, profil tavanı, günlük limit, nezaket
  puanı, ceza süresi. Gizli bilgi (token, anahtar) asla eklenmez.
"""
from __future__ import annotations

import os
import re
from functools import lru_cache
from pathlib import Path

MODEL = "evren-yardim"
ALIASES = {MODEL, "evren-yardım", "evren-help"}
LADDER = [m for m in os.environ.get(
    "YARDIM_LADDER", "qwen3.8-flash-next,deepseek-v4.1-flash,glm-5.3,gemma-4-31b").split(",") if m]
# yardım hızlı olmalı: takılan modelden bu kadar saniye sonra sıradakine geç
TIMEOUT = float(os.environ.get("YARDIM_CANDIDATE_TIMEOUT", "75"))
# yönetici olmayanlara gösterilmeyen README bölümleri (sunucu kurulumu, geliştirme)
ADMIN_SECTIONS = ("## Kurulum", "## Geliştirme", "## Güvenlik notları", "## Lisans", "### Panel",
                  "### Sunucudaki Claude Code")

PUBLIC_MCP = os.environ.get("PUBLIC_MCP_URL", "https://evren-mcp.example.com").rstrip("/")
PUBLIC_ROUTER = os.environ.get("PUBLIC_ROUTER_URL", "https://evren-router.example.com").rstrip("/")

FAQ = """## Sık sorulanlar ve hata kodları
- "Siktiriniz gidiniz başımdan." cevabı: üslup muhafızı mesajı küfür/hakaret saydı, istek EVREN'e gitmedi.
  Yanlış alarm olduğunu düşünüyorsan mesajı yeniden ifade et ya da yöneticiye söyle.
- "Ceza sahasındasın…" cevabı: kısa sürede birkaç kez kapıdan döndün. Süre bitince açılır; düzgün ve
  küfürsüz bir özür ("özür dilerim", "kusura bakma") cezayı hemen kaldırır ve nezaket puanına +5 ekler.
  Yanıt başlığındaki X-Army-Cooldown-Seconds kalan süreyi verir.
- 401: token yok ya da yanlış. `Authorization: Bearer army_...` (ya da `x-api-key`) gönder.
- 403 army_model_forbidden: o modele/moda yetkin yok; yöneticiden panelden izin iste.
- 403 army_no_evren_key: hesabın kendi EVREN anahtarını gerektiriyor ama anahtar yok; yöneticiye ilet.
- 429 army_daily_limit: kişisel günlük token limitin doldu; ertesi gün sıfırlanır.
- 503 / "Model şu anda dolu": EVREN tarafında kapasite dolu. Router otomatik yedeğe geçer; sanal model
  (evren-router) kullanırsan bunu hissetmezsin. Somut model seçtiysen biraz bekle ya da router'a dön.
- Yavaşlık: EVREN yoğunken uzun araçlar (tube_digest, tube_podcast, council) 1-3 dakika sürebilir.
- Hangi model cevap verdi? Yanıt başlıkları: X-Router-Model, X-Router-Reason, X-Router-Tried.
- YouTube "bot olmadığını doğrula": sunucu IP'si bazı videolarda engelleniyor; bu aşılmaz. Başlık/kanal
  yine gelir; altyazıyı/dökümü yapıştır ya da video/ses dosyasını ver. Yönetici YOUTUBE_API_KEY eklerse
  yorumlar ve meta her videoda gelir.
- Sanal modeller: evren-router (dengeli), evren-router-economy (ucuz/hızlı), evren-router-quality (en iyi),
  evren-refuseless (doğrudan cevap modu; güvenli modda kapalı), evren-yardim (bu yardım modu). Hepsi /v1/models listesinde.
- Desteklenen API biçimleri: OpenAI /v1/chat/completions, Anthropic /v1/messages, OpenAI /v1/responses;
  akış (stream) her birinde var.
"""

SYSTEM_HEAD = """Sen "evren-yardim"sın: EVREN ordusunun (EVREN LLM router + MCP araç ordusu) yardım masası.
Görevin kullanıcıya bu sistemi nasıl kullanacağını anlatmak: bağlanma (Claude Code, claude-qwen, Codex,
Cursor, curl, Python), modeller ve router, MCP birlikleri ve araçları, EVRENTUBE, evren-refuseless,
üslup muhafızı, hata mesajları, kota ve izinler.

Kurallar:
- Yalnızca aşağıdaki BİLGİ TABANI'na ve KULLANICININ DURUMU'na dayan. Orada olmayan bir özelliği, aracı,
  komutu ya da adresi UYDURMA; bilmiyorsan "bu bilgi bende yok, yöneticiye sor" de.
- Komut ve yapılandırma örneklerinde gerçek adresleri kullan (router: {router}, MCP: {mcp}).
  Token yerine her zaman `$EVREN_ARMY_TOKEN` yaz; kullanıcının ya da sistemin gerçek token/anahtarını
  asla isteme, yazma, tahmin etme.
- Kişinin yetkisi olmayan bir modeli ya da birliği önerme; gerekiyorsa "yöneticiden izin iste" de.
- Yönetici işleri (panel, .env, docker) yalnızca kullanıcı yöneticiyse ya da açıkça sorarsa anlatılır.
- Kısa ve uygulanabilir ol: önce doğrudan cevap, sonra gerekiyorsa kopyalanabilir komut/kod bloğu.
- Kullanıcının dilinde cevap ver (varsayılan Türkçe).
"""


def _strip_admin(t: str) -> str:
    out, skip, level = [], False, 0
    for line in t.splitlines():
        if line.startswith("#"):
            lv = len(line) - len(line.lstrip("#"))
            if skip and lv <= level:
                skip = False
            if not skip and line.startswith(ADMIN_SECTIONS):
                skip, level = True, lv
        if not skip:
            out.append(line)
    return "\n".join(out)


def _readme() -> str:
    for p in (Path(__file__).resolve().parent.parent / "README.md", Path("/app/README.md")):
        if p.exists():
            t = p.read_text(encoding="utf-8")
            break
    else:
        return "(README bulunamadı)"
    host_r = PUBLIC_ROUTER.split("://", 1)[-1]
    host_m = PUBLIC_MCP.split("://", 1)[-1]
    sq, tl = live_counts()
    if sq:  # README'de elle yazılmış sayılar eskiyse canlı sayılarla değiştir
        t = COUNT_RE.sub(lambda m: f"{sq} birlik{m.group(1)}{tl} araç", t)
    return (t.replace("evren-router.<alan-adın>", host_r).replace("evren-mcp.<alan-adın>", host_m)
             .replace("evren-router.example.com", host_r).replace("evren-mcp.example.com", host_m))


# "6 birlik, 22 araç", "6 birlikte toplam 22 araç", "11 birlik ve 77 araç" gibi ifadeler
COUNT_RE = re.compile(r"\b\d+ birlik((?:te)?(?:,| ve)? (?:toplam )?)\d+ araç")


@lru_cache(maxsize=1)
def live_squads() -> dict:
    """Çalışan koddan birlik → (açıklama, araçlar). Tek kaynak: SQUADS."""
    try:
        from mcp.server.fastmcp import FastMCP
        from .mcp.squads import SQUADS
    except Exception:  # router imajında mcp yoksa
        return {}
    out = {}
    for name, (desc, reg) in SQUADS.items():
        m = FastMCP(name)
        try:
            reg(m)
            out[name] = (desc, m._tool_manager.list_tools())
        except Exception:
            out[name] = (desc, [])
    return out


def live_counts() -> tuple[int, int]:
    sq = live_squads()
    return len(sq), sum(len(t) for _, t in sq.values())


def _catalog() -> str:
    """Çalışan koddan MCP araç kataloğu: birlik → araç adı ve ilk açıklama satırı."""
    sq = live_squads()
    if not sq:
        return "(araç kataloğu üretilemedi)"
    n_sq, n_tl = live_counts()
    lines = [f"## MCP araç kataloğu (canlı, koddan üretildi: {n_sq} birlik, {n_tl} araç)\n"
             f"Sayı ve araç adları için TEK DOĞRU KAYNAK bu bölümdür; başka yerde farklı sayı görürsen bunu esas al.\n"
             f"Tüm birlikler tek uçta: {PUBLIC_MCP}/ordu/mcp ; tek birlik: {PUBLIC_MCP}/<birlik>/mcp"]
    for name, (desc, tools) in sq.items():
        lines.append(f"\n### {name} ({len(tools)} araç): {desc}")
        for t in tools:
            d = " ".join((t.description or "").split())
            params = ", ".join(t.parameters.get("properties", {}).keys())
            lines.append(f"- {t.name}({params}): {d[:300]}")
    return "\n".join(lines)


@lru_cache(maxsize=2)
def knowledge(admin: bool = False) -> str:
    readme = _readme() if admin else _strip_admin(_readme())
    return "\n\n".join(["# BİLGİ TABANI", readme, _catalog(), FAQ])


def user_context(who) -> str:
    from . import auth
    if who is None:
        return "Bilinmiyor."
    try:
        st = auth.get_settings()
        cd = auth.cooldown_left(who.id, st) if who.id else 0
    except Exception:
        cd = 0
    try:
        used = who.tokens_today() if who.id else 0
    except Exception:
        used = 0
    models = "hepsi" if who.allowed_models is None else ", ".join(sorted(who.allowed_models)) or "hiçbiri"
    squads = "hepsi" if who.allowed_squads is None else ", ".join(sorted(who.allowed_squads)) or "hiçbiri"
    lim = f"{used}/{who.daily_tokens} token" if who.daily_tokens else f"{used} token (limitsiz)"
    return "\n".join([
        f"- Ad: {who.name}" + (" (yönetici)" if who.admin else ""),
        f"- İzinli modeller: {models}",
        f"- İzinli MCP birlikleri: {squads}",
        f"- Router profil tavanı: {who.max_profile}",
        f"- Bugünkü kullanım: {lim}",
        f"- Nezaket puanı: {who.kindness:.0f}/100" + (" (muhafızdan muaf)" if who.mood_exempt else ""),
        f"- Ceza süresi: {'%d sn kaldı' % cd if cd else 'yok'}",
        f"- Kendi EVREN anahtarı: {'var' if who.evren_key else 'yok (varsayılan anahtar kullanılıyor)'}",
    ])


def system_prompt(who) -> str:
    return (SYSTEM_HEAD.format(router=PUBLIC_ROUTER, mcp=PUBLIC_MCP)
            + "\n# KULLANICININ DURUMU\n" + user_context(who) + "\n\n" + knowledge(bool(who and who.admin)))


def is_yardim(model: str | None) -> bool:
    return model in ALIASES


def apply(body: dict, path: str, who) -> dict:
    sys_text = system_prompt(who)
    body = dict(body)
    body["model"] = MODEL
    if path == "/messages":
        s = body.get("system")
        body["system"] = ([{"type": "text", "text": sys_text}, *s] if isinstance(s, list)
                          else sys_text + ("\n\n" + s if s else ""))
    elif path == "/responses":
        body["instructions"] = sys_text + ("\n\n" + body["instructions"] if body.get("instructions") else "")
    else:
        body["messages"] = [{"role": "system", "content": sys_text}, *(body.get("messages") or [])]
    return body
