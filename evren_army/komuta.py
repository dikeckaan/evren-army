"""Komuta: yönetim panelindeki her işlemi sözlü komutla yapma.

Yalnız yöneticiye (ARMY_TOKEN) ve panelden "komuta" yetkisi verilmiş kişilere açıktır. Hem MCP'deki `komuta`
birliği hem router'daki `evren-komuta` sohbet modeli bu modülü kullanır.

Güvenlik:
- Komuta yetkisinin kendisi buradan verilemez/alınamaz (yalnız panel); yetki yükseltme yok.
- Geri alınamaz işlemler (silme, token yenileme, EVREN anahtarı, şart kabulü) önce plan olarak gösterilir,
  "onay" gelmeden yürütülmez.
- Dil modeline yalnız istek metni gider; içindeki anahtar/token benzeri diziler maskelenir. Yürütme sonuçları
  (yeni token'lar dahil) modele gönderilmez, doğrudan kişiye döner.
- Her işlem denetim kaydına "komuta:<kişi>" olarak yazılır.
"""
from __future__ import annotations

import json
import re
from dataclasses import dataclass, field
from typing import Any, Awaitable, Callable

import httpx

from . import auth, config

PROFILES = auth.PROFILES
KNOWN_MODELS = ["glm-5.3", "deepseek-v4.1-flash", "qwen3.8-flash-next", "gemma-4-31b", "qwen3-vl-30b",
                "qwen3-embedding-8b", "qwen3-reranker-8b", "qwen3-guard-4b", "laya", "clef", "dots-ocr",
                "deepseek-ocr-2", "qwen3-asr-1.7b", "voxcpm2", "evren-refuseless", "evren-yardim"]


class KomutaError(Exception):
    pass


# ------------------------------------------------------------------ yardımcılar

def find_user(ref: Any) -> dict:
    """İsim, id ya da isim parçasıyla tek kişiyi bulur."""
    users = auth.list_users()
    s = str(ref).strip().lstrip("#")
    if s.isdigit():
        for u in users:
            if u["id"] == int(s):
                return u
    exact = [u for u in users if u["name"].lower() == s.lower()]
    if exact:
        return exact[0]
    part = [u for u in users if s.lower() in u["name"].lower() or s.lower() in (u.get("note") or "").lower()]
    if len(part) == 1:
        return part[0]
    if not part:
        raise KomutaError(f"'{ref}' adında kişi yok. Kişiler: {', '.join(u['name'] for u in users)}")
    raise KomutaError(f"'{ref}' birden çok kişiye uyuyor: {', '.join(u['name'] for u in part)}")


def _csv(v: Any) -> str:
    if v in (None, "", "*", "hepsi", "tümü", "all"):
        return "*"
    if isinstance(v, (list, tuple, set)):
        return ",".join(str(x).strip() for x in v if str(x).strip()) or "*"
    return ",".join(x.strip() for x in str(v).split(",") if x.strip()) or "*"


def _norm_fields(f: dict) -> dict:
    out = {}
    for k, v in (f or {}).items():
        if k in ("allowed_models", "allowed_squads"):
            v = _csv(v)
        elif k in ("active", "mood_exempt", "require_own_key"):
            v = 1 if str(v).lower() in ("1", "true", "evet", "açık", "acik", "on") else 0
        elif k == "safe_mode":
            v = {"genel": 0, "0": 0, "acik": 1, "açık": 1, "1": 1, "true": 1, "kapali": 2, "kapalı": 2, "2": 2,
                 "false": 2}.get(str(v).lower(), v)
            v = int(v)
        elif k == "daily_tokens":
            v = int(float(str(v).replace(".", "").replace(",", "") or 0))
        out[k] = v
    if "commander" in out:
        raise KomutaError("komuta yetkisi yalnız panelden verilir/alınır")
    bad = set(out) - auth.COMMAND_EDITABLE
    if bad:
        raise KomutaError(f"değiştirilemeyen alan: {', '.join(sorted(bad))}. Alanlar: {', '.join(sorted(auth.COMMAND_EDITABLE))}")
    return out


def _brief(u: dict) -> dict:
    keep = ("id", "name", "note", "active", "max_profile", "allowed_models", "allowed_squads", "daily_tokens",
            "today_tokens", "today_requests", "kindness", "incidents", "mood_exempt", "safe_mode", "require_own_key",
            "has_evren_key", "evren_key_hint", "token_hint", "commander", "last_used_at")
    return {k: u.get(k) for k in keep if k in u}


async def _evren(method: str, path: str, key: str, **kw) -> dict:
    async with httpx.AsyncClient(base_url=config.EVREN_BASE_URL, timeout=20) as c:
        r = await c.request(method, path, headers={"Authorization": f"Bearer {key}"}, **kw)
    try:
        return {"status": r.status_code, **(r.json() if r.content else {})}
    except ValueError:
        return {"status": r.status_code, "text": r.text[:300]}


def _key_for(target: str) -> tuple[str, str]:
    if target in ("default", "varsayilan", "varsayılan", "panel"):
        k, _ = auth.default_evren_key()
        name = "varsayılan"
    else:
        u = find_user(target)
        k, name = auth.user_evren_key(u["id"]), u["name"]
    if not k:
        raise KomutaError(f"{name} için EVREN anahtarı tanımlı değil")
    return k, name


# ------------------------------------------------------------------ işlemler

@dataclass
class Op:
    fn: Callable[..., Awaitable[Any]]
    desc: str
    params: str
    confirm: bool = False


async def kisiler(**_) -> list[dict]:
    return [_brief(u) for u in auth.list_users()]


async def kisi(kisi: Any, **_) -> dict:
    return _brief(find_user(kisi))


async def kisi_ekle(actor: str, name: str, **fields) -> dict:
    name = re.sub(r"[^a-z0-9._-]+", "-", str(name).strip().lower()).strip("-")
    if not name:
        raise KomutaError("geçerli bir isim gerekli")
    f = _norm_fields(fields)
    user, token = auth.create_user(actor, name, **{k: f[k] for k in ("note", "max_profile", "allowed_models",
                                                                     "allowed_squads", "daily_tokens") if k in f})
    rest = {k: v for k, v in f.items() if k not in ("note", "max_profile", "allowed_models", "allowed_squads", "daily_tokens")}
    if rest:
        user = auth.update_user(actor, user["id"], rest, auth.COMMAND_EDITABLE)
    return {"kisi": _brief(user), "token": token, "not": "Token yalnız bir kez gösterilir; kişiye güvenli kanaldan iletin."}


async def kisi_guncelle(actor: str, kisi: Any, alanlar: dict | None = None, **fields) -> dict:
    u = find_user(kisi)
    f = _norm_fields({**(alanlar or {}), **fields})
    if not f:
        raise KomutaError("değiştirilecek alan yok")
    return _brief(auth.update_user(actor, u["id"], f, auth.COMMAND_EDITABLE))


async def kisi_durdur(actor: str, kisi: Any, **_) -> dict:
    return await kisi_guncelle(actor, kisi, {"active": 0})


async def kisi_ac(actor: str, kisi: Any, **_) -> dict:
    return await kisi_guncelle(actor, kisi, {"active": 1})


async def token_yenile(actor: str, kisi: Any, **_) -> dict:
    u = find_user(kisi)
    return {"kisi": u["name"], "token": auth.rotate_token(actor, u["id"]),
            "not": "Eski token artık çalışmaz. Yenisi yalnız bir kez gösterilir."}


async def kisi_sil(actor: str, kisi: Any, **_) -> dict:
    u = find_user(kisi)
    auth.delete_user(actor, u["id"])
    return {"silindi": u["name"]}


async def nezaket_sifirla(actor: str, kisi: Any, **_) -> dict:
    u = find_user(kisi)
    auth.reset_kindness(actor, u["id"])
    return {"kisi": u["name"], "nezaket": 100, "ceza": "kaldırıldı"}


async def kullanim(gun: int = 7, kisi: Any = None, **_) -> dict:
    rows = auth.usage_series(min(max(int(gun), 1), 90))
    if kisi:
        name = find_user(kisi)["name"]
        rows = [r for r in rows if r["name"] == name]
    by_person: dict[str, dict] = {}
    by_model: dict[str, int] = {}
    for r in rows:
        p = by_person.setdefault(r["name"], {"istek": 0, "token": 0})
        p["istek"] += r["requests"]
        p["token"] += r["in_tok"] + r["out_tok"]
        by_model[r["model"]] = by_model.get(r["model"], 0) + r["in_tok"] + r["out_tok"]
    return {"gun": gun, "kisi_bazinda": by_person,
            "model_bazinda": dict(sorted(by_model.items(), key=lambda x: -x[1])[:15])}


async def denetim(adet: int = 20, **_) -> list[dict]:
    return auth.audit_log(min(max(int(adet), 1), 200))


async def uslup_olaylari(adet: int = 20, **_) -> list[dict]:
    return auth.mood_events(min(max(int(adet), 1), 200))


async def ayarlar(**_) -> dict:
    return auth.get_settings()


async def ayar_degistir(actor: str, ayarlar: dict | None = None, **values) -> dict:
    v = {**(ayarlar or {}), **values}
    unknown = set(v) - set(auth.SETTING_DEFAULTS)
    if unknown:
        raise KomutaError(f"bilinmeyen ayar: {', '.join(unknown)}. Ayarlar: {', '.join(auth.SETTING_DEFAULTS)}")
    v = {k: ("1" if val is True else "0" if val is False else str(val)) for k, val in v.items()}
    return auth.set_settings(actor, v)


async def anahtar_durumu(**_) -> dict:
    info = auth.default_key_info()
    return {"varsayilan": info, "kendi_anahtari_olanlar": [
        {"kisi": u["name"], "ipucu": u.get("evren_key_hint")} for u in auth.list_users() if u.get("has_evren_key")]}


async def anahtar_ayarla(actor: str, hedef: str, anahtar: str | None = None, **_) -> dict:
    """anahtar boş/None ise kaldırır."""
    key = (anahtar or "").strip() or None
    if key:
        chk = await _evren("GET", "/quota", key)
        if chk["status"] in (401, 403):
            raise KomutaError("EVREN bu anahtarı kabul etmedi (geçersiz ya da kapalı)")
    if hedef in ("default", "varsayilan", "varsayılan", "panel"):
        auth.set_default_evren_key(actor, key)
        return {"varsayilan": auth.default_key_info()}
    u = find_user(hedef)
    return {"kisi": _brief(auth.set_user_evren_key(actor, u["id"], key))}


async def sartlar(hedef: str = "default", **_) -> dict:
    key, name = _key_for(hedef)
    return {"hedef": name, **(await _evren("GET", "/terms/status", key))}


async def sartlari_kabul(actor: str, hedef: str = "default", **_) -> dict:
    key, name = _key_for(hedef)
    st = await _evren("GET", "/terms/status", key)
    if st.get("accepted"):
        return {"hedef": name, "zaten_kabul": True}
    res = await _evren("POST", "/terms/accept", key, json={"version": st.get("current_version")})
    auth.audit(actor, "terms_accept", name, f"v{st.get('current_version')}")
    return {"hedef": name, **res}


async def kota(hedef: str = "default", **_) -> dict:
    key, name = _key_for(hedef)
    return {"hedef": name, **(await _evren("GET", "/quota", key))}


OPS: dict[str, Op] = {
    "kisiler": Op(kisiler, "Tüm kişileri bugünkü kullanım, izin ve durumlarıyla listeler", "-"),
    "kisi": Op(kisi, "Tek kişinin ayrıntısı", "kisi"),
    "kisi_ekle": Op(kisi_ekle, "Yeni kişi ve token oluşturur", "name, note?, max_profile?, allowed_models?, "
                    "allowed_squads?, daily_tokens?, safe_mode?, mood_exempt?, require_own_key?"),
    "kisi_guncelle": Op(kisi_guncelle, "Kişinin izin/limit/ayarlarını değiştirir", "kisi, alanlar{note, active, "
                        "max_profile, allowed_models, allowed_squads, daily_tokens, mood_exempt, require_own_key, safe_mode}"),
    "kisi_durdur": Op(kisi_durdur, "Kişinin token'ını devre dışı bırakır", "kisi"),
    "kisi_ac": Op(kisi_ac, "Durdurulmuş kişiyi yeniden açar", "kisi"),
    "token_yenile": Op(token_yenile, "Kişinin token'ını yeniler (eskisi geçersiz olur)", "kisi", confirm=True),
    "kisi_sil": Op(kisi_sil, "Kişiyi kalıcı olarak siler", "kisi", confirm=True),
    "nezaket_sifirla": Op(nezaket_sifirla, "Nezaket puanını 100'e çeker, ceza süresini kaldırır", "kisi"),
    "kullanim": Op(kullanim, "Kişi ve model bazında token kullanımı", "gun?, kisi?"),
    "denetim": Op(denetim, "Denetim kaydı (kim ne yaptı)", "adet?"),
    "uslup_olaylari": Op(uslup_olaylari, "Üslup muhafızı olayları (küfür/hakaret ölçümleri)", "adet?"),
    "ayarlar": Op(ayarlar, "Genel ayarlar (üslup muhafızı, ceza süresi, güvenli mod)", "-"),
    "ayar_degistir": Op(ayar_degistir, "Genel ayarları değiştirir", "ayarlar{" + ", ".join(auth.SETTING_DEFAULTS) + "}"),
    "anahtar_durumu": Op(anahtar_durumu, "Varsayılan ve kişisel EVREN anahtarlarının durumu (ipucuyla)", "-"),
    "anahtar_ayarla": Op(anahtar_ayarla, "EVREN anahtarı tanımlar ya da kaldırır (anahtar boşsa kaldırır)",
                         "hedef(default|kisi), anahtar?", confirm=True),
    "sartlar": Op(sartlar, "EVREN kullanım şartlarının kabul durumu", "hedef?"),
    "sartlari_kabul": Op(sartlari_kabul, "EVREN kullanım şartlarını kabul eder", "hedef?", confirm=True),
    "kota": Op(kota, "EVREN hesabının kota durumu", "hedef?"),
}

# Sonucu dil modeline özetletilebilen (token/anahtar içermeyen) okuma işlemleri.
READ_ONLY = {"kisiler", "kisi", "kullanim", "denetim", "uslup_olaylari", "ayarlar", "anahtar_durumu", "sartlar", "kota"}

NEEDS_ACTOR = {"kisi_ekle", "kisi_guncelle", "kisi_durdur", "kisi_ac", "token_yenile", "kisi_sil", "nezaket_sifirla",
               "ayar_degistir", "anahtar_ayarla", "sartlari_kabul"}


async def run_op(name: str, args: dict, actor: str) -> Any:
    if name not in OPS:
        raise KomutaError(f"bilinmeyen işlem: {name}")
    a = dict(args or {})
    if name in NEEDS_ACTOR:
        a["actor"] = actor
    return await OPS[name].fn(**a)


# ------------------------------------------------------------------ sözlü komut

SECRET_RE = re.compile(r"\b(?:army_[a-z0-9]+_[A-Za-z0-9_-]{16,}|sk-[A-Za-z0-9_-]{16,}|[A-Za-z0-9_-]{32,})\b")


def mask_secrets(text: str) -> tuple[str, dict[str, str]]:
    found: dict[str, str] = {}

    def rep(m: re.Match) -> str:
        ph = f"<GIZLI_{len(found) + 1}>"
        found[ph] = m.group(0)
        return ph
    return SECRET_RE.sub(rep, text), found


def _unmask(v: Any, secrets: dict[str, str]) -> Any:
    if isinstance(v, str):
        for ph, real in secrets.items():
            v = v.replace(ph, real)
        return v
    if isinstance(v, dict):
        return {k: _unmask(x, secrets) for k, x in v.items()}
    if isinstance(v, list):
        return [_unmask(x, secrets) for x in v]
    return v


def planner_prompt(models: list[str], squads: list[str]) -> str:
    ops = "\n".join(f"- {n}({o.params}): {o.desc}{' [ONAY GEREKİR]' if o.confirm else ''}" for n, o in OPS.items())
    return f"""Sen EVREN ordusu yönetim panelinin komuta asistanısın. Yöneticinin Türkçe isteğini aşağıdaki işlemlerden
oluşan bir plana çevir. Yalnız geçerli JSON döndür:
{{"plan": [{{"op": "işlem_adı", "args": {{...}}}}], "ozet": "planın tek cümlelik Türkçe açıklaması"}}

İŞLEMLER:
{ops}

KURALLAR:
- Kişiyi "kisi" alanında isim olarak ver (kısmi isim olabilir). Yeni kişide "name" kullan.
- allowed_models / allowed_squads virgüllü liste ya da "*" (hepsi). Geçerli modeller: {', '.join(models)}.
  Geçerli birlikler: {', '.join(squads)}.
- max_profile: economy | balanced | quality. safe_mode: genel | acik | kapali. daily_tokens: sayı (0 = sınırsız).
- "<GIZLI_n>" yer tutucularını olduğu gibi kopyala (gerçek anahtarlar sonradan yerine konur).
- Komuta yetkisi verme/alma isteği gelirse plan boş kalsın ve özet bunun yalnız panelden yapılabildiğini söylesin.
- İstek bir soruysa (ör. "kim en çok kullandı?") ilgili okuma işlemlerini planla.
- Anlamadığın ya da işlemlerle yapılamayan isteklerde plan boş, özet nedenini söylesin. Uydurma işlem yazma."""


@dataclass
class Result:
    text: str
    plan: list[dict] = field(default_factory=list)
    pending: bool = False


def _fmt(v: Any) -> str:
    if isinstance(v, (dict, list)):
        return "```json\n" + json.dumps(v, ensure_ascii=False, indent=1, default=str)[:6000] + "\n```"
    return str(v)


PLAN_MARK = "KOMUTA-PLAN:"


def plan_block(plan: list[dict]) -> str:
    """Onay bekleyen planı (gizli değerler maskeli) sohbete gömer; 'onay' cevabında yeniden okunur."""
    return f"\n\n<!-- {PLAN_MARK}{json.dumps(plan, ensure_ascii=False)} -->"


def extract_plan(text: str) -> list[dict] | None:
    m = re.search(re.escape(PLAN_MARK) + r"(\[.*?\]) -->", text or "", re.S)
    try:
        return json.loads(m.group(1)) if m else None
    except ValueError:
        return None


CONFIRM_RE = re.compile(r"^\s*(evet|onay|onayl[ıi]yorum|onayla|tamam|yap|uygula|devam|ok|olur)\b", re.I)


async def execute(plan: list[dict], actor: str, secrets: dict[str, str] | None = None) -> str:
    out = []
    for step in plan:
        name, args = step.get("op"), _unmask(step.get("args") or {}, secrets or {})
        try:
            res = await run_op(name, args, actor)
            out.append(f"✓ **{name}**\n{_fmt(res)}")
        except (KomutaError, KeyError, ValueError, TypeError) as e:
            out.append(f"✗ **{name}**: {e}")
            break
    return "\n\n".join(out) or "Yapılacak işlem yok."


async def command(text: str, actor: str, llm: Callable[[str, str], Awaitable[str]], confirm: bool = False,
                  models: list[str] | None = None, squads: list[str] | None = None) -> Result:
    """Sözlü isteği planlar; onay gerekmiyorsa ya da confirm=True ise yürütür."""
    masked, secrets = mask_secrets(text)
    raw = await llm(planner_prompt(models or [], squads or []), masked)
    try:
        t = raw.strip()
        mt = re.search(r"\{.*\}", t, re.S)
        data = json.loads(mt.group(0) if mt else t)
    except ValueError:
        return Result(f"İsteği plana çeviremedim, daha açık yazar mısın?\n\n(model cevabı: {raw[:300]})")
    plan = [s for s in data.get("plan") or [] if isinstance(s, dict) and s.get("op")]
    ozet = data.get("ozet") or ""
    unknown = [s["op"] for s in plan if s["op"] not in OPS]
    if unknown:
        return Result(f"Plan bilinmeyen işlem içeriyor: {', '.join(unknown)}. Lütfen tekrar ifade et.")
    if not plan:
        return Result(ozet or "Bu istek için yapılacak bir işlem bulamadım.")
    risky = [s for s in plan if OPS[s["op"]].confirm]
    if risky and not confirm:
        lines = "\n".join(f"{i + 1}. `{s['op']}` {json.dumps(s.get('args') or {}, ensure_ascii=False)}"
                          f"{'  ⚠️ geri alınamaz' if OPS[s['op']].confirm else ''}" for i, s in enumerate(plan))
        return Result(f"**Plan:** {ozet}\n\n{lines}\n\nBu plan geri alınamaz adım içeriyor. Uygulamak için "
                      f"**\"onaylıyorum\"** yaz (MCP'de `onay=true`).", plan, pending=True)
    if all(st["op"] in READ_ONLY for st in plan):
        data = {}
        for st in plan:
            try:
                data[st["op"]] = await run_op(st["op"], st.get("args") or {}, actor)
            except (KomutaError, KeyError, ValueError, TypeError) as e:
                data[st["op"]] = f"hata: {e}"
        dump = json.dumps(data, ensure_ascii=False, default=str)[:20000]
        try:
            answer = await llm("Yönetim paneli asistanısın. Yöneticinin isteğini aşağıdaki panel verilerine dayanarak kısa ve "
                               "net Türkçe cevapla; sayıları binlik ayraçla yaz, gerekirse küçük bir tablo kullan. Uydurma. "
                               'Yalnız JSON: {"cevap": "markdown metin"}', f"İSTEK: {masked}\n\nVERİ:\n{dump}")
            mt = re.search(r"\{.*\}", answer, re.S)
            answer = json.loads(mt.group(0) if mt else answer).get("cevap") or answer
        except Exception:
            answer = "\n\n".join(f"**{k}**\n{_fmt(v)}" for k, v in data.items())
        return Result(answer, plan)
    done = await execute(plan, actor, secrets)
    return Result(f"**{ozet}**\n\n{done}" if ozet else done, plan)
