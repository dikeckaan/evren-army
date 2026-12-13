"""Per-person tokens: users, permissions and usage accounting (SQLite, shared by router/mcp/panel)."""
from __future__ import annotations

import hashlib
import hmac
import os
import re
import secrets
import sqlite3
import threading
import time
from dataclasses import dataclass, field
from datetime import date

from . import config

DB_PATH = os.path.join(config.DATA_DIR, "army.db")
PROFILES = ["economy", "balanced", "quality"]
_local = threading.local()

SCHEMA = """
CREATE TABLE IF NOT EXISTS users (
  id INTEGER PRIMARY KEY,
  name TEXT UNIQUE NOT NULL,
  note TEXT DEFAULT '',
  token_hash TEXT UNIQUE NOT NULL,
  token_hint TEXT NOT NULL,
  active INTEGER DEFAULT 1,
  max_profile TEXT DEFAULT 'quality',
  allowed_models TEXT DEFAULT '*',
  allowed_squads TEXT DEFAULT '*',
  daily_tokens INTEGER DEFAULT 0,
  created_at INTEGER,
  last_used_at INTEGER
);
CREATE TABLE IF NOT EXISTS usage (
  user_id INTEGER, day TEXT, model TEXT,
  requests INTEGER DEFAULT 0, in_tok INTEGER DEFAULT 0, out_tok INTEGER DEFAULT 0,
  PRIMARY KEY (user_id, day, model)
);
CREATE TABLE IF NOT EXISTS mood_events (
  t INTEGER, user_id INTEGER, profanity REAL, insult REAL, anger REAL, penalty REAL,
  blocked INTEGER, source TEXT, snippet TEXT
);
CREATE TABLE IF NOT EXISTS settings (k TEXT PRIMARY KEY, v TEXT);
CREATE TABLE IF NOT EXISTS audit (
  t INTEGER, actor TEXT, action TEXT, target TEXT, detail TEXT
);
"""


def db() -> sqlite3.Connection:
    c = getattr(_local, "c", None)
    if c is None:
        os.makedirs(config.DATA_DIR, exist_ok=True)
        c = sqlite3.connect(DB_PATH, timeout=10, isolation_level=None, check_same_thread=False)
        c.row_factory = sqlite3.Row
        c.execute("PRAGMA journal_mode=WAL")
        c.executescript(SCHEMA)
        cols = {r[1] for r in c.execute("PRAGMA table_info(users)")}
        for col, ddl in (("kindness", "REAL DEFAULT 100"), ("incidents", "INTEGER DEFAULT 0"),
                         ("mood_exempt", "INTEGER DEFAULT 0"), ("evren_key_enc", "TEXT"),
                         ("evren_key_hint", "TEXT"), ("require_own_key", "INTEGER DEFAULT 0"),
                         ("safe_mode", "INTEGER DEFAULT 0"), ("commander", "INTEGER DEFAULT 0")):
            if col not in cols:
                c.execute(f"ALTER TABLE users ADD COLUMN {col} {ddl}")
        _local.c = c
    return c


def _hash(token: str) -> str:
    return hashlib.sha256(token.encode()).hexdigest()


@dataclass
class Principal:
    id: int
    name: str
    admin: bool = False
    max_profile: str = "quality"
    allowed_models: set[str] | None = None   # None = all
    allowed_squads: set[str] | None = None
    daily_tokens: int = 0
    kindness: float = 100.0
    mood_exempt: bool = False
    evren_key: str | None = None       # person's own EVREN key (decrypted), if any
    require_own_key: bool = False
    safe_mode: int = 0                 # 0 = genel ayar, 1 = açık, 2 = kapalı
    commander: bool = False            # komuta: paneldeki her işlemi sözlü komutla yapabilir (yalnız panelden verilir)

    @property
    def can_command(self) -> bool:
        return self.admin or self.commander

    def model_ok(self, model: str) -> bool:
        return self.allowed_models is None or model in self.allowed_models

    def squad_ok(self, squad: str) -> bool:
        return self.allowed_squads is None or squad in self.allowed_squads or (
            squad == "ordu" and self.allowed_squads is None)

    def cap_profile(self, profile: str) -> str:
        if profile not in PROFILES:
            profile = "balanced"
        return PROFILES[min(PROFILES.index(profile), PROFILES.index(self.max_profile))]

    def tokens_today(self) -> int:
        r = db().execute("SELECT COALESCE(SUM(in_tok+out_tok),0) FROM usage WHERE user_id=? AND day=?",
                         (self.id, date.today().isoformat())).fetchone()
        return int(r[0])


ADMIN = Principal(id=0, name="admin", admin=True)


def _csv(v: str) -> set[str] | None:
    v = (v or "*").strip()
    return None if v == "*" else {x.strip() for x in v.split(",") if x.strip()}


def authenticate(token: str) -> Principal | None:
    token = (token or "").strip()
    if not token:
        return None
    if config.ARMY_TOKEN and hmac.compare_digest(token.encode(), config.ARMY_TOKEN.encode()):
        return ADMIN
    row = db().execute("SELECT * FROM users WHERE token_hash=?", (_hash(token),)).fetchone()
    if not row or not row["active"]:
        return None
    # sha256 lookup is already constant-time w.r.t. the secret; touch last_used at most once a minute
    now = int(time.time())
    if not row["last_used_at"] or now - row["last_used_at"] > 60:
        db().execute("UPDATE users SET last_used_at=? WHERE id=?", (now, row["id"]))
    return Principal(id=row["id"], name=row["name"], max_profile=row["max_profile"],
                     allowed_models=_csv(row["allowed_models"]), allowed_squads=_csv(row["allowed_squads"]),
                     daily_tokens=row["daily_tokens"] or 0, kindness=row["kindness"] if row["kindness"] is not None else 100.0,
                     mood_exempt=bool(row["mood_exempt"]), evren_key=decrypt(row["evren_key_enc"]),
                     require_own_key=bool(row["require_own_key"]), safe_mode=int(row["safe_mode"] or 0),
                     commander=bool(row["commander"]))


def token_from_headers(headers) -> str:
    h = headers.get("authorization", "")
    return (h[7:] if h.lower().startswith("bearer ") else h).strip() or headers.get("x-api-key", "").strip()


def record_usage(user_id: int, model: str, in_tok: int, out_tok: int) -> None:
    db().execute(
        "INSERT INTO usage(user_id, day, model, requests, in_tok, out_tok) VALUES (?,?,?,1,?,?) "
        "ON CONFLICT(user_id, day, model) DO UPDATE SET requests=requests+1, "
        "in_tok=in_tok+excluded.in_tok, out_tok=out_tok+excluded.out_tok",
        (user_id, date.today().isoformat(), model, int(in_tok or 0), int(out_tok or 0)))


# ------------------------------------------------------------------ admin operations (panel)

SLUG = re.compile(r"[^a-z0-9]+")


def new_token(name: str) -> str:
    slug = SLUG.sub("", name.lower())[:12] or "user"
    return f"army_{slug}_{secrets.token_urlsafe(24)}"


def audit(actor: str, action: str, target: str, detail: str = "") -> None:
    db().execute("INSERT INTO audit VALUES (?,?,?,?,?)", (int(time.time()), actor, action, target, detail))


def create_user(actor: str, name: str, **opts) -> tuple[dict, str]:
    tok = new_token(name)
    db().execute(
        "INSERT INTO users(name, note, token_hash, token_hint, max_profile, allowed_models, allowed_squads,"
        " daily_tokens, created_at) VALUES (?,?,?,?,?,?,?,?,?)",
        (name, opts.get("note", ""), _hash(tok), tok[:14] + "…", opts.get("max_profile", "quality"),
         opts.get("allowed_models", "*"), opts.get("allowed_squads", "*"), int(opts.get("daily_tokens", 0)),
         int(time.time())))
    audit(actor, "create", name)
    u = get_user_by_name(name)
    rest = {k: v for k, v in opts.items() if k in EDITABLE and k not in
            ("note", "max_profile", "allowed_models", "allowed_squads", "daily_tokens")}
    if rest:
        u = update_user(actor, u["id"], rest)
    return u, tok


def rotate_token(actor: str, uid: int) -> str:
    u = get_user(uid)
    tok = new_token(u["name"])
    db().execute("UPDATE users SET token_hash=?, token_hint=? WHERE id=?", (_hash(tok), tok[:14] + "…", uid))
    audit(actor, "rotate", u["name"])
    return tok


EDITABLE = {"note", "active", "max_profile", "allowed_models", "allowed_squads", "daily_tokens", "mood_exempt",
            "require_own_key", "safe_mode", "commander"}
# Komuta (sözlü yönetim) ile değiştirilebilenler: komuta yetkisi kendisi yalnız panelden (tailnet) verilir.
COMMAND_EDITABLE = EDITABLE - {"commander"}


def update_user(actor: str, uid: int, fields: dict, allowed: set[str] | None = None) -> dict:
    f = {k: v for k, v in fields.items() if k in (allowed if allowed is not None else EDITABLE)}
    if "max_profile" in f and f["max_profile"] not in PROFILES:
        raise ValueError("geçersiz profil")
    if f:
        db().execute(f"UPDATE users SET {', '.join(k + '=?' for k in f)} WHERE id=?", (*f.values(), uid))
        audit(actor, "update", get_user(uid)["name"], str(f))
    return get_user(uid)


def delete_user(actor: str, uid: int) -> None:
    u = get_user(uid)
    db().execute("DELETE FROM users WHERE id=?", (uid,))
    audit(actor, "delete", u["name"])


def get_user(uid: int) -> dict:
    r = db().execute("SELECT * FROM users WHERE id=?", (uid,)).fetchone()
    if not r:
        raise KeyError(uid)
    return _public(r)


def get_user_by_name(name: str) -> dict:
    return _public(db().execute("SELECT * FROM users WHERE name=?", (name,)).fetchone())


def _public(r) -> dict:
    d = dict(r)
    d.pop("token_hash", None)
    d["has_evren_key"] = bool(d.pop("evren_key_enc", None))
    return d


def list_users() -> list[dict]:
    today = date.today().isoformat()
    rows = db().execute(
        "SELECT u.*, COALESCE(SUM(g.in_tok+g.out_tok),0) AS today_tokens, COALESCE(SUM(g.requests),0) AS today_requests "
        "FROM users u LEFT JOIN usage g ON g.user_id=u.id AND g.day=? GROUP BY u.id ORDER BY u.name", (today,)).fetchall()
    return [_public(r) for r in rows]


def usage_series(days: int = 14) -> list[dict]:
    rows = db().execute(
        "SELECT g.day, COALESCE(u.name, CASE g.user_id WHEN 0 THEN 'admin' ELSE '#'||g.user_id END) AS name, "
        "g.model, g.requests, g.in_tok, g.out_tok FROM usage g LEFT JOIN users u ON u.id=g.user_id "
        "WHERE g.day >= date('now', ?) ORDER BY g.day", (f"-{days} day",)).fetchall()
    return [dict(r) for r in rows]


def audit_log(limit: int = 50) -> list[dict]:
    return [dict(r) for r in db().execute("SELECT * FROM audit ORDER BY t DESC LIMIT ?", (limit,))]


# ------------------------------------------------------------------ settings & mood

SETTING_DEFAULTS = {"mood_measure": "1", "mood_block": "1", "mood_deep": "1", "mood_reply": "",
                    # ceza süresi: pencere içinde N engel -> M dakika her mesaj kapıdan döner (özür affettirir)
                    "mood_cooldown": "1", "mood_cooldown_n": "3", "mood_cooldown_window": "10",
                    "mood_cooldown_minutes": "15", "mood_cooldown_reply": "",
                    # güvenli mod: qwen3-guard ile istek ve cevap içerik filtresi (kişi bazında açılıp kapatılabilir)
                    "safe_mode": "0", "safe_mode_output": "1", "safe_mode_reply": ""}


def get_settings() -> dict:
    d = dict(SETTING_DEFAULTS)
    d.update({r["k"]: r["v"] for r in db().execute("SELECT k, v FROM settings")})
    return d


SETTING_RANGES = {"mood_cooldown_n": (1, 20), "mood_cooldown_window": (1, 240), "mood_cooldown_minutes": (1, 1440)}


def set_settings(actor: str, values: dict) -> dict:
    for k, v in list(values.items()):
        if k in SETTING_RANGES:
            lo, hi = SETTING_RANGES[k]
            try:
                values[k] = v = str(min(hi, max(lo, int(float(v)))))
            except (TypeError, ValueError):
                values.pop(k)
                continue
        if k in SETTING_DEFAULTS:
            db().execute("INSERT INTO settings(k, v) VALUES (?,?) ON CONFLICT(k) DO UPDATE SET v=excluded.v", (k, str(v)))
    audit(actor, "settings", "mood", str({k: v for k, v in values.items() if k in SETTING_DEFAULTS}))
    return get_settings()


def record_mood(user_id: int, m: dict, pen: float, blocked: bool, text: str) -> float:
    """Updates the person's kindness score (EMA, 0..100) and returns the new value."""
    row = db().execute("SELECT kindness FROM users WHERE id=?", (user_id,)).fetchone()
    old = row["kindness"] if row and row["kindness"] is not None else 100.0
    new = round(0.85 * old + 0.15 * (100 - pen), 2)
    flagged = blocked or pen >= 25
    db().execute("UPDATE users SET kindness=?, incidents=incidents+? WHERE id=?", (new, 1 if flagged else 0, user_id))
    if flagged:
        db().execute("INSERT INTO mood_events VALUES (?,?,?,?,?,?,?,?,?)",
                     (int(time.time()), user_id, m["profanity"], m["insult"], m["anger"], pen, int(blocked),
                      m.get("source", ""), text[:160]))
    return new


def cooldown_left(user_id: int, st: dict) -> int:
    """Kişi ceza süresindeyse kalan saniye, değilse 0. Son 'af' olayından önceki engeller sayılmaz."""
    if st.get("mood_cooldown") != "1":
        return 0
    now = int(time.time())
    n, win, mins = int(st["mood_cooldown_n"]), int(st["mood_cooldown_window"]) * 60, int(st["mood_cooldown_minutes"]) * 60
    af = db().execute("SELECT MAX(t) FROM mood_events WHERE user_id=? AND source='af'", (user_id,)).fetchone()[0] or 0
    ts = [r[0] for r in db().execute(
        "SELECT t FROM mood_events WHERE user_id=? AND blocked=1 AND source!='ceza' AND t>? AND t>? ORDER BY t DESC LIMIT ?",
        (user_id, af, now - win - mins, n))]
    if len(ts) < n or ts[0] - ts[-1] > win:
        return 0
    return max(0, ts[0] + mins - now)


def mood_note(user_id: int, source: str, text: str, kindness_bonus: float = 0) -> None:
    db().execute("INSERT INTO mood_events VALUES (?,?,?,?,?,?,?,?,?)",
                 (int(time.time()), user_id, 0, 0, 0, 0, 1 if source == "ceza" else 0, source, text[:160]))
    if kindness_bonus:
        db().execute("UPDATE users SET kindness=MIN(100, COALESCE(kindness,100)+?) WHERE id=?", (kindness_bonus, user_id))


def mood_events(limit: int = 50) -> list[dict]:
    return [dict(r) for r in db().execute(
        "SELECT e.*, COALESCE(u.name, '#'||e.user_id) AS name FROM mood_events e "
        "LEFT JOIN users u ON u.id=e.user_id ORDER BY e.t DESC LIMIT ?", (limit,))]


def reset_kindness(actor: str, uid: int) -> None:
    db().execute("UPDATE users SET kindness=100, incidents=0 WHERE id=?", (uid,))
    audit(actor, "reset_kindness", get_user(uid)["name"])


# ------------------------------------------------------------------ EVREN keys (encrypted at rest)

def _fernet():
    from cryptography.fernet import Fernet
    import base64
    secret = os.environ.get("EVREN_ARMY_SECRET") or config.ARMY_TOKEN
    return Fernet(base64.urlsafe_b64encode(hashlib.sha256(b"evren-army-v1:" + secret.encode()).digest()))


def encrypt(v: str) -> str:
    return _fernet().encrypt(v.encode()).decode()


def decrypt(v: str | None) -> str | None:
    if not v:
        return None
    try:
        return _fernet().decrypt(v.encode()).decode()
    except Exception:
        return None


def key_hint(k: str) -> str:
    return k[:14] + "…" + k[-4:]


def set_user_evren_key(actor: str, uid: int, key: str | None) -> dict:
    if key:
        db().execute("UPDATE users SET evren_key_enc=?, evren_key_hint=? WHERE id=?", (encrypt(key), key_hint(key), uid))
    else:
        db().execute("UPDATE users SET evren_key_enc=NULL, evren_key_hint=NULL WHERE id=?", (uid,))
    audit(actor, "evren_key_set" if key else "evren_key_clear", get_user(uid)["name"])
    return get_user(uid)


def user_evren_key(uid: int) -> str | None:
    r = db().execute("SELECT evren_key_enc FROM users WHERE id=?", (uid,)).fetchone()
    return decrypt(r["evren_key_enc"]) if r else None


_default_cache: tuple[float, str | None] = (0.0, None)


def default_evren_key() -> tuple[str | None, str]:
    """Panel-set default key wins over .env. Cached 5s (router hot path)."""
    global _default_cache
    now = time.time()
    if now - _default_cache[0] > 5:
        r = db().execute("SELECT v FROM settings WHERE k='default_evren_key_enc'").fetchone()
        _default_cache = (now, decrypt(r["v"]) if r else None)
    if _default_cache[1]:
        return _default_cache[1], "panel"
    return (config.EVREN_API_KEY or None), ".env"


def set_default_evren_key(actor: str, key: str | None) -> None:
    global _default_cache
    if key:
        for k, v in (("default_evren_key_enc", encrypt(key)), ("default_evren_key_hint", key_hint(key))):
            db().execute("INSERT INTO settings(k, v) VALUES (?,?) ON CONFLICT(k) DO UPDATE SET v=excluded.v", (k, v))
    else:
        db().execute("DELETE FROM settings WHERE k IN ('default_evren_key_enc', 'default_evren_key_hint')")
    _default_cache = (0.0, None)
    audit(actor, "default_key_set" if key else "default_key_clear", "varsayılan")


def default_key_info() -> dict:
    key, src = default_evren_key()
    if not key:
        return {"set": False, "source": None, "hint": None}
    return {"set": True, "source": src, "hint": key_hint(key)}


class NoEvrenKey(Exception):
    pass


def evren_key_for(who: "Principal") -> tuple[str, str]:
    """Which EVREN key this person's requests go out with: (key, 'own'|'panel'|'.env')."""
    if who.evren_key:
        return who.evren_key, "own"
    if who.require_own_key:
        raise NoEvrenKey("Bu kişi için kendi EVREN anahtarı zorunlu ama tanımlı değil")
    key, src = default_evren_key()
    if not key:
        raise NoEvrenKey("Sunucuda EVREN anahtarı tanımlı değil")
    return key, src
