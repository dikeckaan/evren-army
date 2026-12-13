"""EVRENTUBE: YouTube ve her türlü linkten içerik çeker, özetler, yorumlar, sorgular.

Kaynaklar (sırayla denenir)
- YouTube meta veri + yorumlar: YouTube Data API v3 (YOUTUBE_API_KEY) -> oEmbed -> yt-dlp
- Altyazı / döküm: yt-dlp altyazıları -> yt-dlp ses + qwen3-asr -> kullanıcının verdiği döküm/medya
- Diğer video siteleri (Vimeo, X, Dailymotion, TikTok ...): yt-dlp
- Web sayfası / makale: trafilatura;  PDF: pypdf;  görsel: görü modeli
"""
from __future__ import annotations

import asyncio
import hashlib
import json
import os
import re
import shutil
import tempfile
import time
from pathlib import Path
from typing import Annotated, Any
from urllib.parse import urlsplit, parse_qs, urlparse

import httpx
from pydantic import Field

from mcp.server.fastmcp import FastMCP

from .common import DATA, OUT, check_url, safe_get, EvrenError, api, download_link, host_hint, load_media, message_text, out_path, post_json

YT_KEY = os.environ.get("YOUTUBE_API_KEY", "")
YTDLP_EXTRA = os.environ.get("YT_DLP_ARGS", "").split()
CACHE_DIR = DATA / "tube"
MAX_CHARS = int(os.environ.get("TUBE_MAX_CHARS", "350000"))
UA = "Mozilla/5.0 (X11; Linux x86_64) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/131 Safari/537.36"
# Sayfa okuyucu kendini dürüstçe tanıtır (Wikimedia gibi siteler sahte tarayıcı kimliğini engeller)
READER_UA = os.environ.get("TUBE_READER_UA", "evren-army-reader/1.0 (self-hosted; +https://github.com/dikeckaan/evren-army) httpx")
_mem: dict[str, dict] = {}

STYLES = {
    "ozet": "Tarafsız, net bir özet çıkar.",
    "elestirmen": "Keskin bir eleştirmen gibi değerlendir: güçlü/zayıf yanlar, iddiaların sağlamlığı, puan (10 üzerinden).",
    "roast": "Videoyu/içeriği ve yaratıcısını acımasızca, komik ve argo bir dille roast et. Küfür serbest.",
    "akademik": "Akademik bir hakem gibi incele: yöntem, kaynak, mantık hataları, eksik bağlam.",
    "tldr": "En fazla 5 madde, her biri tek cümle.",
    "fan": "Coşkulu bir hayran gibi anlat ama bilgiyi doğru ver.",
    "dogrulama": "Her önemli iddiayı listele; doğru / şüpheli / yanlış / doğrulanamaz diye işaretle ve nedenini yaz.",
    "shorts": "Kısa video (Shorts/Reels) için en viral 5 kesiti zaman damgasıyla öner, her biri için başlık ve kanca cümlesi yaz.",
}


# ------------------------------------------------------------------ link tipleri

def yt_id(url: str) -> str | None:
    u = urlparse(url.strip())
    host = (u.hostname or "").lower().removeprefix("www.").removeprefix("m.").removeprefix("music.")
    if host == "youtu.be":
        return u.path.strip("/").split("/")[0] or None
    if host.endswith("youtube.com") or host == "youtube-nocookie.com":
        if u.path == "/watch":
            return (parse_qs(u.query).get("v") or [None])[0]
        m = re.match(r"^/(?:shorts|embed|live|v)/([\w-]{6,})", u.path)
        if m:
            return m.group(1)
    if re.fullmatch(r"[\w-]{11}", url.strip()):
        return url.strip()
    return None


def _key(url: str) -> str:
    return hashlib.sha1(url.encode()).hexdigest()[:16]


def _ts(sec: float) -> str:
    sec = int(sec)
    return f"{sec // 3600}:{sec % 3600 // 60:02d}:{sec % 60:02d}" if sec >= 3600 else f"{sec // 60:02d}:{sec % 60:02d}"


def _iso_dur(s: str) -> int:
    m = re.fullmatch(r"P(?:(\d+)D)?T?(?:(\d+)H)?(?:(\d+)M)?(?:(\d+)S)?", s or "")
    if not m:
        return 0
    d, h, mi, se = (int(x or 0) for x in m.groups())
    return d * 86400 + h * 3600 + mi * 60 + se


# ------------------------------------------------------------------ yt-dlp

async def _run(*args: str, timeout: int = 180, cwd: str | None = None) -> tuple[int, str, str]:
    p = await asyncio.create_subprocess_exec(*args, cwd=cwd, stdout=asyncio.subprocess.PIPE,
                                             stderr=asyncio.subprocess.PIPE)
    try:
        out, err = await asyncio.wait_for(p.communicate(), timeout)
    except asyncio.TimeoutError:
        p.kill()
        return 124, "", "zaman aşımı"
    return p.returncode or 0, out.decode(errors="replace"), err.decode(errors="replace")


# YouTube bot doğrulamasına takılan videolar: aynı engele defalarca çarpıp beklememek için
# BLOCK_TTL boyunca yt-dlp hiç çağrılmaz (meta/yorum/kare/ses adımları anında geçilir).
BLOCK_TTL = int(os.environ.get("TUBE_BLOCK_TTL", "1800"))
_blocked: dict[str, float] = {}
_BOT = "ERROR: Sign in to confirm you're not a bot"


def _block_key(args: tuple[str, ...]) -> str | None:
    url = next((a for a in args if a.startswith("http")), None)
    return (yt_id(url) or url) if url else None


YT_HOSTS = ("youtube.com", "youtu.be", "youtube-nocookie.com")


async def _ytdlp(*args: str, timeout: int = 180, cwd: str | None = None) -> tuple[int, str, str]:
    """Son argüman her zaman URL'dir. '--' ile seçeneklerden ayrılır (argüman enjeksiyonu: '--exec', '-o',
    '--config-location' gibi değerler URL diye verilemez) ve YouTube dışı adresler SSRF denetiminden geçer."""
    *opts, url = args
    if not url.startswith(("http://", "https://")):
        return 1, "", "ERROR: yalnız http(s) bağlantıları desteklenir"
    host = (urlsplit(url).hostname or "").lower()
    if not any(host == h or host.endswith("." + h) for h in YT_HOSTS):
        try:
            await check_url(url)
        except EvrenError as e:
            return 1, "", f"ERROR: {e}"
    args = (*opts, "--", url)
    k = _block_key(args)
    if k and _blocked.get(k, 0) > time.time():
        return 1, "", _BOT + " (önbellek)"
    code, out, err = await _run("yt-dlp", *args, timeout=timeout, cwd=cwd)
    if k and code != 0 and ("not a bot" in err or "Sign in to confirm" in err):
        _blocked[k] = time.time() + BLOCK_TTL
    return code, out, err


def _clean_downloads(max_age: int = 7 * 3600) -> None:
    """Süresi geçmiş indirmeleri (dl-*) siler; disk dolmasın."""
    now = time.time()
    for f in OUT.rglob("dl-*"):
        try:
            if f.is_file() and now - f.stat().st_mtime > max_age:
                f.unlink()
        except OSError:
            pass


def _ytdlp_err(err: str) -> str:
    lines = [l for l in err.splitlines() if l.startswith("ERROR")]
    msg = (lines[-1] if lines else err.strip()[-300:])
    msg = re.split(r"\. (?:Use --cookies|This helps|See )", msg)[0][:240]
    if "not a bot" in msg or "Sign in" in msg:
        msg = ("YouTube bu videoyu sunucu IP'sine vermedi (bot doğrulaması). Meta veri ve yorumlar için "
               "YOUTUBE_API_KEY tanımlayın; döküm için videonun altyazı/ses dosyasını 'transcript_text' ya da "
               "'media' parametresiyle verin.")
        return msg
    return msg


async def ytdlp_info(url: str) -> dict:
    code, out, err = await _ytdlp("--dump-single-json", "--skip-download", "--no-playlist",
                                "--no-warnings", *YTDLP_EXTRA, url, timeout=45)
    if code != 0:
        raise EvrenError(_ytdlp_err(err))
    return json.loads(out)


def parse_vtt(vtt: str) -> list[tuple[float, str]]:
    cues, cur_t, last = [], None, ""
    for line in vtt.splitlines():
        m = re.match(r"(\d+):(\d\d):(\d\d)[.,](\d+)\s+-->", line) or re.match(r"(\d\d):(\d\d)[.,](\d+)\s+-->", line)
        if m:
            g = m.groups()
            cur_t = (int(g[0]) * 3600 + int(g[1]) * 60 + int(g[2])) if len(g) == 4 else int(g[0]) * 60 + int(g[1])
            continue
        if cur_t is None or not line.strip() or line.startswith(("WEBVTT", "Kind:", "Language:", "NOTE")):
            continue
        text = re.sub(r"<[^>]+>", "", line).strip()
        if text and text != last:
            cues.append((float(cur_t), text))
            last = text
    return cues


def group_cues(cues: list[tuple[float, str]], every: int = 30) -> str:
    out, block, start = [], [], None
    for t, txt in cues:
        if start is None:
            start = t
        if t - start >= every and block:
            out.append(f"[{_ts(start)}] " + " ".join(block))
            block, start = [], t
        block.append(txt)
    if block:
        out.append(f"[{_ts(start or 0)}] " + " ".join(block))
    return "\n".join(out)


async def ytdlp_subs(url: str, langs: str) -> tuple[str, str] | None:
    with tempfile.TemporaryDirectory() as d:
        code, _, err = await _ytdlp("--skip-download", "--no-playlist", "--no-warnings",
                                  "--write-subs", "--write-auto-subs", "--sub-langs", langs,
                                  "--sub-format", "vtt/best", "--convert-subs", "vtt", "-o", "s.%(ext)s",
                                  *YTDLP_EXTRA, url, timeout=120, cwd=d)
        files = sorted(Path(d).glob("*.vtt"), key=lambda p: (".orig" not in p.name, p.name))
        if not files:
            if code != 0:
                raise EvrenError(_ytdlp_err(err))
            return None
        f = files[0]
        return group_cues(parse_vtt(f.read_text(errors="replace"))), f.suffixes[-2].strip(".") if len(f.suffixes) > 1 else "?"


def pick_track(info: dict, language: str | None) -> tuple[str, str, str] | None:
    """(dil, tür, vtt url): elle yazılmış altyazı > orijinal dilin otomatik altyazısı > en/tr otomatik."""
    subs, auto = info.get("subtitles") or {}, info.get("automatic_captions") or {}
    vlang = (info.get("language") or "").split("-")[0]
    wanted = [x for x in (language, vlang, "tr", "en") if x]

    def vtt(fmts):
        return next((f["url"] for f in fmts or [] if f.get("ext") == "vtt"), None)
    for w in wanted:
        for k, fm in subs.items():
            if (k == w or k.startswith(w + "-")) and k != "live_chat" and vtt(fm):
                return k, "elle", vtt(fm)
    for k, fm in auto.items():
        if k.endswith("-orig") and vtt(fm):
            return k, "otomatik", vtt(fm)
    for w in wanted:
        if vtt(auto.get(w)):
            return w, "otomatik", vtt(auto[w])
    return None


async def subs_from_info(info: dict, language: str | None) -> tuple[str, str] | None:
    tr = pick_track(info, language)
    if not tr:
        return None
    async with httpx.AsyncClient(timeout=30, headers={"User-Agent": UA}) as c:
        r = await c.get(tr[2])
        if r.status_code != 200 or "-->" not in r.text:
            raise EvrenError(f"altyazı indirilemedi (HTTP {r.status_code})")
    return group_cues(parse_vtt(r.text)), f"{tr[0]}, {tr[1]}"


async def asr_file(path: Path, language: str | None = None) -> str:
    """Uzun sesleri 10 dakikalık parçalara bölüp qwen3-asr ile döker (zaman damgalı)."""
    with tempfile.TemporaryDirectory() as d:
        code, _, err = await _run("ffmpeg", "-nostdin", "-loglevel", "error", "-i", str(path), "-vn", "-ac", "1",
                                  "-ar", "16000", "-c:a", "libmp3lame", "-b:a", "48k", "-f", "segment",
                                  "-segment_time", "600", f"{d}/p%03d.mp3", timeout=600)
        if code != 0:
            raise EvrenError(f"ffmpeg: {err[-300:]}")
        parts = sorted(Path(d).glob("p*.mp3"))
        sem = asyncio.Semaphore(3)

        async def one(i: int, p: Path) -> str:
            async with sem:
                form = {"model": "qwen3-asr-1.7b", "response_format": "text"}
                if language:
                    form["language"] = language
                r = await api().post("/audio/transcriptions", data=form,
                                     files={"file": (p.name, p.read_bytes(), "audio/mpeg")})
                if r.status_code >= 400:
                    raise EvrenError(f"asr HTTP {r.status_code}: {r.text[:300]}")
                txt = r.text.strip()
                try:
                    txt = json.loads(txt).get("text", txt)
                except (ValueError, AttributeError):
                    pass
                return f"[{_ts(i * 600)}] {txt}"
        return "\n".join(await asyncio.gather(*[one(i, p) for i, p in enumerate(parts)]))


async def ytdlp_audio_transcript(url: str, language: str | None) -> str:
    with tempfile.TemporaryDirectory() as d:
        code, _, err = await _ytdlp("--no-playlist", "--no-warnings", "-f", "bestaudio[filesize<200M]/bestaudio/best",
                                  "--max-filesize", "300M", "-o", "a.%(ext)s", *YTDLP_EXTRA, url, timeout=600, cwd=d)
        files = list(Path(d).glob("a.*"))
        if code != 0 or not files:
            raise EvrenError(_ytdlp_err(err))
        return await asr_file(files[0], language)


async def ytdlp_frames(url: str, n: int = 8) -> list[str]:
    """Videodan eşit aralıklı n kare (data URI, 512px) çıkarır."""
    import base64
    with tempfile.TemporaryDirectory() as d:
        code, _, err = await _ytdlp("--no-playlist", "--no-warnings", "-f",
                                  "worstvideo[height>=240][ext=mp4]/worst[ext=mp4]/worstvideo/worst",
                                  "--max-filesize", "300M", "-o", "v.%(ext)s", *YTDLP_EXTRA, url, timeout=600, cwd=d)
        files = list(Path(d).glob("v.*"))
        if code != 0 or not files:
            raise EvrenError(_ytdlp_err(err))
        return await frames_of(files[0], n)


async def frames_of(video: Path, n: int = 8) -> list[str]:
    import base64
    code, out, _ = await _run("ffprobe", "-v", "error", "-show_entries", "format=duration", "-of", "csv=p=0", str(video))
    dur = float(out.strip() or 0) or 60.0
    uris = []
    with tempfile.TemporaryDirectory() as d:
        for i in range(n):
            t = dur * (i + 0.5) / n
            f = f"{d}/f{i}.jpg"
            await _run("ffmpeg", "-nostdin", "-loglevel", "error", "-ss", f"{t:.2f}", "-i", str(video),
                       "-frames:v", "1", "-vf", "scale=512:-2", "-q:v", "5", f, timeout=60)
            if os.path.exists(f):
                uris.append((t, "data:image/jpeg;base64," + base64.b64encode(Path(f).read_bytes()).decode()))
    return [f"{_ts(t)}|{u}" for t, u in uris]


# ------------------------------------------------------------------ YouTube Data API / oEmbed

async def yt_api(path: str, **params) -> dict:
    async with httpx.AsyncClient(timeout=20) as c:
        r = await c.get(f"https://www.googleapis.com/youtube/v3/{path}", params={"key": YT_KEY, **params})
        if r.status_code >= 400:
            raise EvrenError(f"YouTube API {r.status_code}: {r.text[:300]}")
        return r.json()


async def yt_meta(vid: str, url: str, info: dict | None = None) -> dict:
    if YT_KEY:
        try:
            d = await yt_api("videos", part="snippet,contentDetails,statistics", id=vid)
            if d.get("items"):
                it = d["items"][0]
                sn, st = it["snippet"], it.get("statistics", {})
                return {"source": "youtube-api", "id": vid, "title": sn["title"], "channel": sn["channelTitle"],
                        "published": sn["publishedAt"], "description": sn.get("description", "")[:5000],
                        "tags": sn.get("tags", [])[:30], "duration_s": _iso_dur(it["contentDetails"]["duration"]),
                        "views": int(st.get("viewCount", 0)), "likes": int(st.get("likeCount", 0)),
                        "comments": int(st.get("commentCount", 0)), "language": sn.get("defaultAudioLanguage")}
        except EvrenError:
            pass
    if info:
        return _from_info(info, "yt-dlp")
    try:
        return _from_info(await ytdlp_info(url), "yt-dlp")
    except EvrenError as e:
        ytdlp_error = str(e)
    async with httpx.AsyncClient(timeout=15) as c:
        r = await c.get("https://www.youtube.com/oembed", params={"url": f"https://www.youtube.com/watch?v={vid}", "format": "json"})
        if r.status_code == 200:
            j = r.json()
            return {"source": "oembed", "id": vid, "title": j.get("title"), "channel": j.get("author_name"),
                    "note": "yalnız başlık/kanal alınabildi: " + ytdlp_error}
    raise EvrenError(f"video bilgisi alınamadı: {ytdlp_error}")


def _from_info(info: dict, src: str) -> dict:
    chapters = [f"[{_ts(c['start_time'])}] {c['title']}" for c in info.get("chapters") or []]
    return {"source": src, "id": info.get("id"), "title": info.get("title"),
            "channel": info.get("channel") or info.get("uploader"), "published": info.get("upload_date"),
            "description": (info.get("description") or "")[:5000], "tags": (info.get("tags") or [])[:30],
            "duration_s": info.get("duration"), "views": info.get("view_count"), "likes": info.get("like_count"),
            "comments": info.get("comment_count"), "language": info.get("language"), "chapters": chapters,
            "site": info.get("extractor_key")}


async def yt_comments(vid: str, url: str, n: int) -> list[dict]:
    if n <= 0:
        return []
    if YT_KEY:
        out, tok = [], None
        try:
            while len(out) < n:
                d = await yt_api("commentThreads", part="snippet", videoId=vid, maxResults=min(100, n - len(out)),
                                 order="relevance", textFormat="plainText", **({"pageToken": tok} if tok else {}))
                for it in d.get("items", []):
                    s = it["snippet"]["topLevelComment"]["snippet"]
                    out.append({"author": s.get("authorDisplayName"), "likes": s.get("likeCount", 0),
                                "replies": it["snippet"].get("totalReplyCount", 0), "text": s.get("textDisplay", "")[:1000]})
                tok = d.get("nextPageToken")
                if not tok:
                    break
            return out
        except EvrenError:
            pass
    code, out, err = await _ytdlp("--skip-download", "--no-playlist", "--no-warnings", "--write-comments",
                                "--extractor-args", f"youtube:max_comments={n},all,0;comment_sort=top",
                                "--dump-single-json", *YTDLP_EXTRA, url, timeout=180)
    if code != 0:
        return []
    cs = json.loads(out).get("comments") or []
    return [{"author": c.get("author"), "likes": c.get("like_count", 0), "text": (c.get("text") or "")[:1000]}
            for c in cs if c.get("parent") in (None, "root")][:n]


# ------------------------------------------------------------------ web sayfası / dosya

async def read_page(url: str) -> dict:
    r = await safe_get(url, headers={"User-Agent": READER_UA})
    r.raise_for_status()
    if True:
        ctype = r.headers.get("content-type", "").split(";")[0]
        body = r.content
    if ctype == "application/pdf" or url.lower().endswith(".pdf"):
        import io
        from pypdf import PdfReader
        rd = PdfReader(io.BytesIO(body))
        text = "\n\n".join(f"[sayfa {i + 1}] " + (p.extract_text() or "") for i, p in enumerate(rd.pages[:300]))
        return {"kind": "pdf", "url": url, "title": (rd.metadata or {}).get("/Title") or url, "text": text}
    if ctype.startswith("image/"):
        return {"kind": "image", "url": url, "title": url, "image": url}
    import trafilatura
    html = body.decode(r.encoding or "utf-8", errors="replace")
    j = trafilatura.extract(html, url=url, output_format="json", with_metadata=True, include_comments=True,
                            include_tables=True, favor_recall=True)
    if j:
        d = json.loads(j)
        return {"kind": "page", "url": url, "title": d.get("title"), "author": d.get("author"),
                "published": d.get("date"), "site": d.get("sitename"), "text": d.get("text") or "",
                "page_comments": d.get("comments") or ""}
    txt = re.sub(r"<[^>]+>", " ", html)
    return {"kind": "page", "url": url, "title": url, "text": re.sub(r"\s+", " ", txt)[:MAX_CHARS]}


# ------------------------------------------------------------------ toplayıcı

async def gather(url: str, transcript: bool = True, comments: int = 60, language: str | None = None,
                 transcript_text: str | None = None, media: str | None = None, refresh: bool = False) -> dict:
    key = _key(f"{url}|{transcript}|{comments}|{bool(transcript_text)}|{media}")
    cache = CACHE_DIR / f"{key}.json"
    if not refresh:
        if key in _mem:
            return _mem[key]
        if cache.exists() and time.time() - cache.stat().st_mtime < 86400:
            _mem[key] = json.loads(cache.read_text())
            return _mem[key]
    notes: list[str] = []
    vid = yt_id(url)
    doc: dict[str, Any] = {"url": url}
    if vid:
        doc["kind"] = "youtube"
        try:
            info = await ytdlp_info(url)
        except EvrenError as e:
            info = None
            notes.append(f"yt-dlp: {e}")
        doc["meta"] = await yt_meta(vid, url, info)
        cs, tr = await asyncio.gather(
            yt_comments(vid, url, comments),
            _transcript(url, transcript, language, transcript_text, media, notes, info),
        )
        doc["comments"], doc["transcript"] = cs, tr
        if comments and not cs:
            notes.append("yorumlar alınamadı (YOUTUBE_API_KEY tanımlı değil ya da video yorumlara kapalı)")
    else:
        try:
            info = await ytdlp_info(url)
            # Generic çıkarıcı sayfadaki gömülü medyayı yakalar (ör. Vikipedi); bunlar sayfa olarak okunur
            if info.get("extractor_key") not in ("Generic", "HTML5MediaEmbed") and info.get("duration"):
                doc["kind"] = "video"
                doc["meta"] = _from_info(info, "yt-dlp")
                doc["comments"] = [{"author": c.get("author"), "likes": c.get("like_count", 0), "text": (c.get("text") or "")[:1000]}
                                   for c in (info.get("comments") or [])][:comments]
                doc["transcript"] = await _transcript(url, transcript, language, transcript_text, media, notes, info)
        except EvrenError:
            pass
        if "kind" not in doc:
            page = await read_page(url)
            doc.update(page)
            doc["meta"] = {k: page.get(k) for k in ("title", "author", "published", "site")}
    doc["notes"] = notes
    for k in ("transcript", "text"):
        if isinstance(doc.get(k), str) and len(doc[k]) > MAX_CHARS:
            doc[k] = doc[k][:MAX_CHARS] + "\n…[kesildi]"
            notes.append(f"{k} {MAX_CHARS} karakterde kesildi")
    CACHE_DIR.mkdir(parents=True, exist_ok=True)
    cache.write_text(json.dumps(doc, ensure_ascii=False))
    _mem[key] = doc
    return doc


async def _transcript(url, want, language, given, media, notes, info: dict | None = None) -> str:
    if given:
        return given
    if media:
        data, _ = await load_media(media)
        with tempfile.NamedTemporaryFile(suffix=Path(media).suffix or ".bin") as f:
            f.write(data)
            f.flush()
            return await asr_file(Path(f.name), language)
    if not want:
        return ""
    if info is None and yt_id(url) and any("bot doğrulaması" in n for n in notes):
        return ""  # aynı engele tekrar çarpmayalım; not zaten düşüldü
    try:
        r = await subs_from_info(info, language) if info else await ytdlp_subs(
            url, f"{language}.*,{language}" if language else ".*-orig,tr,en")
        if r and r[0]:
            notes.append(f"döküm: altyazı ({r[1]})")
            return r[0]
        notes.append("videoda altyazı yok, ses dökülüyor")
    except EvrenError as e:
        notes.append(f"altyazı alınamadı: {e}")
    try:
        t = await ytdlp_audio_transcript(url, language)
        notes.append("döküm: ses + qwen3-asr")
        return t
    except EvrenError as e:
        notes.append(f"ses dökümü alınamadı: {e}")
        return ""


def render(doc: dict, comments_max: int = 80) -> str:
    m = doc.get("meta") or {}
    lines = [f"KAYNAK: {doc['url']}  (tür: {doc.get('kind')})"]
    for k in ("title", "channel", "author", "site", "published", "duration_s", "views", "likes", "comments", "language"):
        if m.get(k) not in (None, "", []):
            v = _ts(m[k]) if k == "duration_s" else m[k]
            lines.append(f"{k}: {v}")
    if m.get("tags"):
        lines.append("etiketler: " + ", ".join(m["tags"]))
    if m.get("chapters"):
        lines.append("BÖLÜMLER:\n" + "\n".join(m["chapters"]))
    if m.get("description"):
        lines.append("AÇIKLAMA:\n" + m["description"])
    if doc.get("transcript"):
        lines.append("DÖKÜM (zaman damgalı):\n" + doc["transcript"])
    if doc.get("text"):
        lines.append("METİN:\n" + doc["text"])
    if doc.get("page_comments"):
        lines.append("SAYFA YORUMLARI:\n" + doc["page_comments"][:20000])
    cs = doc.get("comments") or []
    if cs:
        lines.append(f"İZLEYİCİ YORUMLARI ({len(cs)}, beğeniye göre):\n" + "\n".join(
            f"- ({c.get('likes', 0)}👍) {c.get('author')}: {c['text']}" for c in cs[:comments_max]))
    if doc.get("notes"):
        lines.append("NOTLAR: " + " | ".join(doc["notes"]))
    return "\n\n".join(lines)


async def _llm(system: str, user: Any, direct: bool, max_tokens: int = 6000, profile: str | None = None) -> tuple[str, str]:
    """Yazı üretimi: düşünme kapalı (bütçe cevaba gitsin). Boş cevapta başka modelle bir kez daha dener."""
    model = "evren-refuseless" if direct else "evren-router"
    headers = {"X-Router-Profile": profile} if profile and not direct else {}
    headers["X-Router-Candidate-Timeout"] = os.environ.get("TUBE_CANDIDATE_TIMEOUT", "90")
    msgs = [{"role": "system", "content": system}, {"role": "user", "content": user}]
    try:
        data, h = await post_json("/chat/completions", {"model": model, "max_tokens": max_tokens, "thinking": False,
                                                        "messages": msgs}, headers=headers)
    except EvrenError as e:
        if "army_safe_mode" not in str(e):
            raise
        model = "evren-router"  # güvenli moddaki hesap: normal yönlendirmeye düş
        data, h = await post_json("/chat/completions", {"model": model, "max_tokens": max_tokens, "thinking": False,
                                                        "messages": msgs}, headers=headers)
    text, used = message_text(data).strip(), h.get("x-router-model") or data.get("model", model)
    if not text:
        alt = "deepseek-v4.1-flash" if used != "deepseek-v4.1-flash" else "qwen3.8-flash-next"
        data, _ = await post_json("/chat/completions", {"model": alt, "max_tokens": max_tokens + 4000, "messages": msgs})
        text, used = message_text(data).strip(), alt
    if not text:
        raise EvrenError("model boş cevap döndü, tekrar deneyin")
    return text, used


async def visual_notes(url: str, doc: dict, n: int, media: str | None) -> str:
    if media:
        data, _ = await load_media(media)
        with tempfile.NamedTemporaryFile(suffix=Path(media).suffix or ".mp4") as f:
            f.write(data)
            f.flush()
            frames = await frames_of(Path(f.name), n)
    else:
        frames = await ytdlp_frames(url, n)
    parts: list[dict] = []
    for fr in frames:
        ts, uri = fr.split("|", 1)
        parts += [{"type": "text", "text": f"Kare {ts}:"}, {"type": "image_url", "image_url": {"url": uri}}]
    parts.append({"type": "text", "text": "Bu kareler bir videodan eşit aralıklarla alındı. Her kare için ekranda ne "
                  "olduğunu (kişiler, metin, grafik, ortam) zaman damgasıyla kısaca yaz, sonra genel görsel üslubu özetle."})
    data, _ = await post_json("/chat/completions", {"model": "gemma-4-31b", "max_tokens": 3000,
                                                    "messages": [{"role": "user", "content": parts}]})
    return message_text(data)


# ------------------------------------------------------------------ MCP araçları

URL = Annotated[str, Field(description="YouTube linki (watch, youtu.be, shorts, live) ya da herhangi bir web/video/PDF linki")]
TRANSCRIPT = Annotated[str | None, Field(description="Opsiyonel: videonun dökümü/altyazısı elinizdeyse buraya yapıştırın")]
MEDIA = Annotated[str | None, Field(description="Opsiyonel: video/ses dosyası (/data altı yol veya URL); döküm ve kareler buradan çıkarılır")]


def register_tube(m: FastMCP) -> None:
    from .studio import register_studio
    register_studio(m)

    @m.tool()
    async def tube_fetch(url: URL, comments: int = 60, transcript: bool = True, language: str | None = None,
                         transcript_text: TRANSCRIPT = None, media: MEDIA = None, refresh: bool = False) -> dict:
        """Linkin ham içeriğini çeker: başlık, kanal, süre, istatistikler, bölümler, zaman damgalı döküm,
        beğeniye göre izleyici yorumları; web sayfası/PDF ise metni. 24 saat önbelleklenir."""
        doc = await gather(url, transcript, comments, language, transcript_text, media, refresh)
        d = dict(doc)
        for k in ("transcript", "text"):
            if isinstance(d.get(k), str) and len(d[k]) > 30000:
                d[k] = d[k][:30000] + f"\n…[{len(doc[k])} karakterin ilk 30000'i; tamamı için tube_ask kullanın]"
        return d

    @m.tool()
    async def tube_digest(
        url: URL,
        style: Annotated[str, Field(description="ozet | elestirmen | roast | akademik | tldr | fan | dogrulama | shorts")] = "ozet",
        question: Annotated[str | None, Field(description="Özellikle cevaplanmasını istediğiniz soru")] = None,
        look: Annotated[bool, Field(description="true: videodan kareler çıkarıp görsel içeriği de analiz eder")] = False,
        direct: Annotated[bool, Field(description="true: yorumu doğrudan cevap modu (evren-refuseless) ile yapar; roast üslubunda otomatik")] = False,
        comments: int = 80, language: str | None = None,
        transcript_text: TRANSCRIPT = None, media: MEDIA = None, answer_language: str = "Türkçe",
    ) -> str:
        """İçeriği izler/okur ve yorumlar: özet, zaman damgalı bölümler, ana iddialar, izleyici yorumlarının
        nabzı (duygu dağılımı, öne çıkan görüşler, en komik yorumlar) ve seçilen üslupta kendi değerlendirmesi."""
        doc = await gather(url, True, comments, language, transcript_text, media)
        ctx = render(doc)
        if look:
            try:
                ctx += "\n\nGÖRSEL NOTLAR:\n" + await visual_notes(url, doc, 8, media)
            except EvrenError as e:
                ctx += f"\n\nGÖRSEL NOTLAR alınamadı: {e}"
        sys_ = (f"Sen EVRENTUBE'sun: videoları ve web içeriklerini izleyip yorumlayan keskin bir analistsin. "
                f"Cevap dili: {answer_language}. Üslup: {STYLES.get(style, style)}\n"
                "Yapı:\n1) Tek paragraf ne anlatıyor\n2) Zaman damgalı ana bölümler (döküm varsa)\n"
                "3) Ana iddialar/bilgiler ve sağlamlıkları\n4) İzleyici nabzı: yorumlardaki duygu dağılımı (% olarak tahmin), "
                "tekrar eden görüşler, en ilginç/komik 3 yorum (yorum yoksa atla)\n5) Senin yorumun\n"
                "Sadece verilen içeriğe dayan; döküm yoksa bunu açıkça söyle ve başlık/açıklama/yorumlardan çıkarım yap.")
        user = ctx + (f"\n\nÖZEL SORU: {question}" if question else "")
        text, used = await _llm(sys_, user, direct or style == "roast")
        meta = doc.get("meta") or {}
        return f"[{meta.get('title') or url} · model: {used}]\n{text}"

    @m.tool()
    async def tube_ask(url: URL, question: str, language: str | None = None,
                       transcript_text: TRANSCRIPT = None, media: MEDIA = None, direct: bool = False) -> str:
        """Video/sayfa hakkında soru sorar; cevap zaman damgası/alıntıyla kaynak gösterir."""
        doc = await gather(url, True, 40, language, transcript_text, media)
        sys_ = ("Yalnızca verilen içeriğe dayanarak cevap ver. Her iddia için [mm:ss] zaman damgası ya da kısa alıntı ver. "
                "İçerikte yoksa 'içerikte geçmiyor' de. Kullanıcının dilinde cevapla.")
        text, used = await _llm(sys_, render(doc, 40) + f"\n\nSORU: {question}", direct, 3000)
        return f"[model: {used}]\n{text}"

    @m.tool()
    async def tube_comments_pulse(url: URL, n: Annotated[int, Field(description="İncelenecek yorum sayısı (en fazla 500)")] = 200) -> str:
        """Yorum bölümünün nabzı: duygu dağılımı, ana temalar, tartışma konuları, toksiklik, en çok beğenilen
        görüşler, videoya yönelik eleştiriler ve en komik yorumlar."""
        vid = yt_id(url)
        if not vid:
            raise EvrenError("yorum analizi şimdilik yalnız YouTube linkleri için")
        meta, cs = await asyncio.gather(yt_meta(vid, url), yt_comments(vid, url, min(n, 500)))
        if not cs:
            raise EvrenError("yorumlar alınamadı: .env içine YOUTUBE_API_KEY ekleyin (YouTube Data API v3, ücretsiz)")
        body = f"VİDEO: {meta.get('title')} — {meta.get('channel')}\n\n" + "\n".join(
            f"- ({c.get('likes', 0)}👍) {c['text']}" for c in cs)
        sys_ = ("YouTube yorumlarını analiz et. Ver: (1) duygu dağılımı yüzde olarak (olumlu/olumsuz/nötr/alaycı), "
                "(2) 5-8 ana tema ve her birinden örnek yorum, (3) izleyicilerin videoya itirazları/düzeltmeleri, "
                "(4) toksiklik oranı tahmini, (5) en komik 3 yorum, (6) yaratıcıya 3 somut öneri. Türkçe yaz.")
        text, used = await _llm(sys_, body, False, 4000)
        return f"[{len(cs)} yorum · model: {used}]\n{text}"

    @m.tool()
    async def tube_compare(urls: Annotated[list[str], Field(description="2-6 link")], question: str = "Bu içerikleri karşılaştır") -> str:
        """Birden çok video/makaleyi yan yana koyar: ortak noktalar, çelişkiler, hangisi daha güvenilir."""
        if not 2 <= len(urls) <= 6:
            raise EvrenError("2 ile 6 arası link verin")
        docs = await asyncio.gather(*[gather(u, True, 20) for u in urls], return_exceptions=True)
        parts = []
        for i, (u, d) in enumerate(zip(urls, docs), 1):
            parts.append(f"=== İÇERİK {i} ===\n" + (render(d, 20)[:120000] if isinstance(d, dict) else f"{u}: alınamadı ({d})"))
        sys_ = ("Birden çok içeriği karşılaştır: her birinin tezi, ortak noktalar, çelişkiler (kim neyi farklı söylüyor), "
                "kanıt kalitesi, hangisinin daha güvenilir olduğu ve neden. Tablo kullan. Türkçe.")
        text, used = await _llm(sys_, "\n\n".join(parts) + f"\n\nSORU: {question}", False, 6000, "quality")
        return f"[model: {used}]\n{text}"

    @m.tool()
    async def tube_quiz(url: URL, n: int = 10, level: str = "orta") -> str:
        """İçerikten çoktan seçmeli quiz üretir (cevap anahtarı ve zaman damgalarıyla)."""
        doc = await gather(url, True, 0)
        sys_ = (f"Verilen içerikten {n} soruluk, {level} zorlukta çoktan seçmeli (A-D) quiz hazırla. "
                "Sonda cevap anahtarı ve her cevabın geçtiği [mm:ss]. Türkçe.")
        text, used = await _llm(sys_, render(doc, 0), False, 4000)
        return f"[model: {used}]\n{text}"

    @m.tool()
    async def tube_podcast(url: URL, voice: str = "kaan", minutes: int = 2, style: str = "ozet") -> dict:
        """İçeriği radyo sunucusu gibi anlatan sesli özet üretir (voxcpm2). Ses dosyasının yolunu döner."""
        doc = await gather(url, True, 30)
        words = max(80, minutes * 140)
        sys_ = (f"Bu içeriği {words} kelimelik, sesli okunacak akıcı bir radyo/podcast anlatımına çevir. "
                f"Üslup: {STYLES.get(style, style)} Madde işareti, emoji, başlık, markdown kullanma; düz konuşma metni yaz. Türkçe.")
        script, used = await _llm(sys_, render(doc, 30), style == "roast", 3000)
        script = re.sub(r"[*#_`>\[\]]", "", script).strip()
        if not script:
            raise EvrenError("anlatım metni üretilemedi")
        r = await api().post("/audio/speech", json={"model": "voxcpm2", "input": script, "voice": voice, "response_format": "mp3"})
        if r.status_code >= 400:
            raise EvrenError(f"tts HTTP {r.status_code}: {r.text[:300]}")
        p = out_path("evrentube", "mp3")
        p.write_bytes(r.content)
        return {"path": str(p), "host_path": host_hint(p), "bytes": len(r.content), "script": script, "model": used}

    @m.tool()
    async def tube_download(
        url: URL,
        quality: Annotated[str, Field(description="360 | 480 | 720 | 1080 | ses (yalnız mp3)")] = "720",
    ) -> dict:
        """Videoyu sunucuda indirir (mp4, görüntü+ses birleşik; ya da mp3) ve süreli bir indirme linki döner.
        Kişinin bilgisayarına yt-dlp/ffmpeg kurmasına gerek kalmaz. Link token istemez, ~6 saat geçerlidir;
        en fazla 3 saatlik ve 1 GB'lık videolar. Not: YouTube sunucu IP'sine bot doğrulaması uygulayabilir;
        o zaman hata döner ve video kişinin kendi bilgisayarından indirilmelidir."""
        _clean_downloads()
        audio = str(quality).lower() in ("ses", "audio", "mp3")
        h = int(re.sub(r"\D", "", str(quality)) or 720) if not audio else 0
        h = min([360, 480, 720, 1080], key=lambda x: abs(x - h)) if h else 0
        with tempfile.TemporaryDirectory() as d:
            if audio:
                fmt = ["-f", "bestaudio/best", "-x", "--audio-format", "mp3", "--audio-quality", "4"]
            else:
                fmt = ["-f", f"bv*[height<={h}][ext=mp4]+ba[ext=m4a]/b[height<={h}][ext=mp4]/bv*[height<={h}]+ba/b[height<={h}]/b",
                       "--merge-output-format", "mp4"]
            code, out, err = await _ytdlp("--no-playlist", "--no-warnings", "--no-simulate", "--print", "%(title)s\t%(duration)s",
                                          *fmt, "--max-filesize", "1G", "--match-filter", "!is_live & duration<10800",
                                          "-o", "dl.%(ext)s", *YTDLP_EXTRA, url, timeout=1200, cwd=d)
            files = [f for f in Path(d).glob("dl.*") if f.suffix not in (".part", ".ytdl")]
            if code != 0 or not files:
                if not err.strip() and code == 0:
                    raise EvrenError("video indirilemedi: canlı yayın, 3 saatten uzun ya da 1 GB'tan büyük olabilir")
                if "not a bot" in err or "Sign in to confirm" in err:
                    raise EvrenError("YouTube bu sunucunun IP'sine video vermiyor (bot doğrulaması). Bu video "
                                     "kişinin kendi bilgisayarından indirilmeli (yt-dlp + ffmpeg).")
                raise EvrenError(_ytdlp_err(err))
            title, _, dur = (out.strip().splitlines() or [""])[0].partition("\t")
            ext = files[0].suffix.lstrip(".") or ("mp3" if audio else "mp4")
            slug = re.sub(r"[^\w-]+", "-", title.lower(), flags=re.U).strip("-")[:50] or "video"
            dest = out_path(f"dl-{slug}", ext)
            shutil.move(str(files[0]), dest)
        size = dest.stat().st_size
        return {"title": title, "duration_s": int(float(dur)) if dur.replace(".", "").isdigit() else None,
                "format": ext if audio else f"{ext} ≤{h}p", "size_mb": round(size / 1e6, 1),
                **download_link(dest), "path": str(dest),
                "not": "Linki tarayıcıda aç ya da: curl -L -o dosya.mp4 '<link>'"}

    @m.tool()
    async def read_link(url: Annotated[str, Field(description="Web sayfası, haber, blog, PDF linki")],
                        question: str | None = None, summarize: bool = False) -> str:
        """Herhangi bir linkin ana metnini temiz şekilde çeker (reklam/menü olmadan). question veya summarize
        verilirse içeriği okuyup cevaplar."""
        page = await read_page(url)
        if page.get("kind") == "image":
            data, _ = await post_json("/chat/completions", {"model": "gemma-4-31b", "max_tokens": 2000, "messages": [
                {"role": "user", "content": [{"type": "image_url", "image_url": {"url": url}},
                                             {"type": "text", "text": question or "Bu görseli ayrıntılı açıkla."}]}]})
            return message_text(data)
        if not question and not summarize:
            head = f"# {page.get('title')}\n" + " · ".join(str(page[k]) for k in ("author", "published", "site") if page.get(k))
            return head + "\n\n" + page["text"][:60000]
        q = question or "Bu içeriği özetle: ana fikir, önemli noktalar, varsa tartışmalı iddialar."
        text, used = await _llm("Yalnız verilen metne dayan, alıntıyla kaynak göster. Kullanıcının dilinde cevapla.",
                                render({**page, "meta": page}) + f"\n\nSORU: {q}", False, 3000)
        return f"[model: {used}]\n{text}"
