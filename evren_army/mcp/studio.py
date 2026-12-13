"""EVRENTUBE stüdyo araçları: anlatımlı video üretimi, YouTube arama, kanal karnesi, SEO paketi.

EVREN filosunda görsel/video üreten bir model yok; video şöyle kurulur:
  LLM sahne senaryosu (JSON) → voxcpm2 ile sahne sahne seslendirme → Pillow ile sahne kartları
  (varsa videodan alınmış karelerin bulanık arka planı üstüne başlık, ekran metni, altyazı) →
  ffmpeg ile her sahne sesin süresi kadar, geçişlerle birleştirilir → mp4.
"""
from __future__ import annotations

import asyncio
import base64
import json
import re
import tempfile
from io import BytesIO
from pathlib import Path
from typing import Annotated, Any

from pydantic import Field

from mcp.server.fastmcp import FastMCP

from .common import EvrenError, api, host_hint, out_path
from . import tube as T

FONT_BOLD = "/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf"
FONT = "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf"
PALETTES = [((15, 23, 42), (79, 70, 229)), ((24, 24, 27), (220, 38, 38)), ((6, 78, 59), (16, 185, 129)),
            ((30, 27, 75), (236, 72, 153)), ((12, 74, 110), (56, 189, 248)), ((67, 20, 7), (249, 115, 22))]
SIZES = {"dikey": (720, 1280), "yatay": (1280, 720), "kare": (1080, 1080)}


# ------------------------------------------------------------------ video

def _wrap(draw, text: str, font, width: int) -> list[str]:
    lines, cur = [], ""
    for w in text.split():
        t = (cur + " " + w).strip()
        if draw.textlength(t, font=font) <= width:
            cur = t
        else:
            if cur:
                lines.append(cur)
            cur = w
    if cur:
        lines.append(cur)
    return lines


def _card(size: tuple[int, int], i: int, n: int, heading: str, onscreen: str, caption: str,
          brand: str, bg_jpeg: bytes | None) -> bytes:
    from PIL import Image, ImageDraw, ImageFilter, ImageFont
    W, H = size
    c1, c2 = PALETTES[i % len(PALETTES)]
    img = Image.new("RGB", size, c1)
    if bg_jpeg:
        bg = Image.open(BytesIO(bg_jpeg)).convert("RGB")
        s = max(W / bg.width, H / bg.height)
        bg = bg.resize((int(bg.width * s) + 1, int(bg.height * s) + 1))
        bg = bg.crop(((bg.width - W) // 2, (bg.height - H) // 2, (bg.width - W) // 2 + W, (bg.height - H) // 2 + H))
        img = Image.blend(bg.filter(ImageFilter.GaussianBlur(6)), Image.new("RGB", size, c1), 0.55)
    else:
        grad = Image.new("RGB", (1, H))
        for y in range(H):
            t = y / H
            grad.putpixel((0, y), tuple(int(c1[k] * (1 - t) + c2[k] * t * 0.6) for k in range(3)))
        img = grad.resize(size)
    d = ImageDraw.Draw(img)
    m = int(W * 0.08)
    big = ImageFont.truetype(FONT_BOLD, int(min(W, H) * 0.075))
    mid = ImageFont.truetype(FONT_BOLD, int(min(W, H) * 0.052))
    small = ImageFont.truetype(FONT, int(min(W, H) * 0.034))
    tiny = ImageFont.truetype(FONT_BOLD, int(min(W, H) * 0.028))
    # üst: marka + sahne no
    d.text((m, m * 0.7), brand.upper()[:40], font=tiny, fill=(255, 255, 255, 200))
    d.text((W - m, m * 0.7), f"{i + 1}/{n}", font=tiny, fill=(255, 255, 255), anchor="ra")
    # başlık (vurgu çizgisiyle)
    y = int(H * (0.22 if H > W else 0.18))
    d.rectangle([m, y - 14, m + int(W * 0.12), y - 6], fill=c2)
    for line in _wrap(d, heading, big, W - 2 * m)[:3]:
        d.text((m, y), line, font=big, fill=(255, 255, 255))
        y += int(big.size * 1.2)
    y += int(big.size * 0.5)
    for line in _wrap(d, onscreen, mid, W - 2 * m)[:5]:
        d.text((m, y), line, font=mid, fill=(226, 232, 240))
        y += int(mid.size * 1.3)
    # alt: altyazı kutusu
    cap = _wrap(d, caption, small, W - 2 * m - 40)[:4]
    if cap:
        bh = int(len(cap) * small.size * 1.35 + 40)
        top = H - m - bh - 20
        ov = Image.new("RGBA", size, (0, 0, 0, 0))
        ImageDraw.Draw(ov).rounded_rectangle([m, top, W - m, top + bh], radius=18, fill=(0, 0, 0, 150))
        img = Image.alpha_composite(img.convert("RGBA"), ov).convert("RGB")
        d = ImageDraw.Draw(img)
        yy = top + 20
        for line in cap:
            d.text((W // 2, yy), line, font=small, fill=(255, 255, 255), anchor="ma")
            yy += int(small.size * 1.35)
    # ilerleme çubuğu
    d.rectangle([0, H - 10, W, H], fill=(255, 255, 255))
    d.rectangle([0, H - 10, int(W * (i + 1) / n), H], fill=c2)
    out = BytesIO()
    img.save(out, "PNG")
    return out.getvalue()


async def _tts(text: str, voice: str) -> bytes:
    r = await api().post("/audio/speech", json={"model": "voxcpm2", "input": text, "voice": voice,
                                                "response_format": "mp3"})
    if r.status_code >= 400:
        raise EvrenError(f"tts HTTP {r.status_code}: {r.text[:300]}")
    return r.content


async def _duration(p: Path) -> float:
    code, out, _ = await T._run("ffprobe", "-v", "error", "-show_entries", "format=duration", "-of", "csv=p=0",
                                str(p), timeout=30)
    try:
        return float(out.strip())
    except ValueError:
        return 4.0


def _json_from(text: str) -> dict:
    m = re.search(r"\{.*\}", text, re.S)
    if not m:
        raise EvrenError("senaryo JSON üretilemedi")
    return json.loads(m.group(0))


async def make_video(scenes: list[dict], title: str, voice: str, fmt: str, frames: list[bytes]) -> dict:
    size = SIZES.get(fmt, SIZES["dikey"])
    n = len(scenes)
    sem = asyncio.Semaphore(3)

    async def voice_of(s):
        async with sem:
            return await _tts(s["narration"], voice)

    audios = await asyncio.gather(*[voice_of(s) for s in scenes])
    with tempfile.TemporaryDirectory() as d:
        dd = Path(d)
        segs = []
        for i, (s, a) in enumerate(zip(scenes, audios)):
            (dd / f"a{i}.mp3").write_bytes(a)
            dur = await _duration(dd / f"a{i}.mp3") + 0.6
            png = await asyncio.to_thread(_card, size, i, n, s.get("heading", ""), s.get("onscreen", ""),
                                          s["narration"], title, frames[i % len(frames)] if frames else None)
            (dd / f"c{i}.png").write_bytes(png)
            fade = f"fade=t=in:st=0:d=0.35,fade=t=out:st={max(dur - 0.35, 0):.2f}:d=0.35"
            code, _, err = await T._run(
                "ffmpeg", "-y", "-loop", "1", "-framerate", "25", "-i", f"c{i}.png", "-i", f"a{i}.mp3",
                "-t", f"{dur:.2f}", "-vf", f"{fade},format=yuv420p", "-c:v", "libx264", "-preset", "veryfast",
                "-tune", "stillimage", "-c:a", "aac", "-b:a", "128k", "-ar", "44100", "-af", "apad",
                f"s{i}.mp4", timeout=300, cwd=d)
            if code != 0:
                raise EvrenError(f"ffmpeg sahne {i + 1}: {err[-300:]}")
            segs.append(f"file 's{i}.mp4'")
        (dd / "list.txt").write_text("\n".join(segs))
        p = out_path("evrentube-video", "mp4")
        code, _, err = await T._run("ffmpeg", "-y", "-f", "concat", "-safe", "0", "-i", "list.txt", "-c", "copy",
                                    "-movflags", "+faststart", str(p), timeout=300, cwd=d)
        if code != 0:
            raise EvrenError(f"ffmpeg birleştirme: {err[-300:]}")
    return {"path": str(p), "host_path": host_hint(p), "bytes": p.stat().st_size,
            "seconds": round(await _duration(p), 1), "scenes": n, "size": f"{size[0]}x{size[1]}"}


# ------------------------------------------------------------------ YouTube API yardımcıları

def _need_key():
    if not T.YT_KEY:
        raise EvrenError("bu araç YouTube Data API ister: .env içine YOUTUBE_API_KEY ekleyin")


async def _videos(ids: list[str]) -> list[dict]:
    out = []
    for k in range(0, len(ids), 50):
        d = await T.yt_api("videos", part="snippet,statistics,contentDetails", id=",".join(ids[k:k + 50]))
        for it in d.get("items", []):
            sn, st = it["snippet"], it.get("statistics", {})
            out.append({"id": it["id"], "url": f"https://youtu.be/{it['id']}", "title": sn["title"],
                        "channel": sn["channelTitle"], "published": sn["publishedAt"][:10],
                        "duration": T._ts(T._iso_dur(it["contentDetails"]["duration"]) or 0),
                        "duration_s": T._iso_dur(it["contentDetails"]["duration"]) or 0,
                        "views": int(st.get("viewCount", 0)), "likes": int(st.get("likeCount", 0)),
                        "comments": int(st.get("commentCount", 0))})
    return out


def _n(x: int) -> str:
    return f"{x:,}".replace(",", ".")


def _table(vs: list[dict]) -> str:
    rows = ["| # | Video | Kanal | Tarih | Süre | İzlenme | Beğeni | Yorum |", "|---|---|---|---|---|---|---|---|"]
    for i, v in enumerate(vs, 1):
        t = v["title"].replace("|", "/")[:70]
        rows.append(f"| {i} | [{t}]({v['url']}) | {v['channel']} | {v['published']} | {v['duration']} | "
                    f"{_n(v['views'])} | {_n(v['likes'])} | {_n(v['comments'])} |")
    return "\n".join(rows)


async def _resolve_channel(ch: str) -> str:
    ch = ch.strip()
    m = re.search(r"(UC[\w-]{22})", ch)
    if m:
        return m.group(1)
    m = re.search(r"@([\w.\-]+)", ch)
    if m:
        d = await T.yt_api("channels", part="id", forHandle="@" + m.group(1))
        if d.get("items"):
            return d["items"][0]["id"]
    if T.yt_id(ch):  # video linki verilmişse kanalını bul
        d = await T.yt_api("videos", part="snippet", id=T.yt_id(ch))
        if d.get("items"):
            return d["items"][0]["snippet"]["channelId"]
    d = await T.yt_api("search", part="snippet", type="channel", q=ch, maxResults=1)
    if d.get("items"):
        return d["items"][0]["snippet"]["channelId"]
    raise EvrenError(f"kanal bulunamadı: {ch}")


# ------------------------------------------------------------------ araçlar

def register_studio(m: FastMCP) -> None:
    @m.tool()
    async def tube_video(
        url: Annotated[str | None, Field(description="Özetlenecek video/sayfa linki (ya da text verin)")] = None,
        text: Annotated[str | None, Field(description="Link yerine konu ya da ham metin: 'kara delikler 60 sn'de' gibi")] = None,
        format: Annotated[str, Field(description="dikey (Shorts/Reels/TikTok) | yatay (YouTube) | kare")] = "dikey",
        seconds: Annotated[int, Field(description="Hedef süre (20-180 sn)")] = 60,
        style: Annotated[str, Field(description="ozet | elestirmen | roast | akademik | tldr | fan | dogrulama | shorts")] = "shorts",
        voice: Annotated[str, Field(description="deniz, ece (kadın) | emre, kaan (erkek)")] = "kaan",
        frames: Annotated[bool, Field(description="true: kaynak videodan kareleri arka plan yapar (indirilebiliyorsa)")] = True,
    ) -> dict:
        """Anlatımlı kısa video üretir (mp4): senaryo + seslendirme + sahne kartları + altyazı.
        Bir linkten (video/haber/PDF) ya da serbest konudan. EVREN'de görüntü üreten model olmadığı için
        görseller tasarım kartıdır; kaynak video indirilebiliyorsa kareleri arka plan olur."""
        if not url and not text:
            raise EvrenError("url ya da text verin")
        seconds = max(20, min(seconds, 180))
        n = max(3, min(10, round(seconds / 9)))
        if url:
            doc = await T.gather(url, True, 20)
            src, title = T.render(doc, 20), (doc.get("meta") or {}).get("title") or url
        else:
            src, title = f"KONU / METİN:\n{text}", text[:60]
        words = int(seconds * 2.3)
        sys_ = (f"Bu içerikten {seconds} saniyelik, {n} sahnelik anlatımlı bir video senaryosu yaz. "
                f"Üslup: {T.STYLES.get(style, style)} Toplam anlatım yaklaşık {words} kelime. "
                "İlk sahne güçlü bir kanca olsun, son sahne net bir kapanış. Yalnızca şu JSON'u döndür:\n"
                '{"title": "kısa video başlığı", "scenes": [{"heading": "en fazla 6 kelime", '
                '"onscreen": "ekranda yazacak en fazla 14 kelimelik vurgu", "narration": "seslendirilecek 1-3 cümle"}]}\n'
                "narration düz konuşma metni olsun: emoji, markdown, kısaltma ve parantez kullanma. Türkçe.")
        raw, used = await T._llm(sys_, src, style == "roast", 3000)
        plan = _json_from(raw)
        scenes = [s for s in plan.get("scenes", []) if s.get("narration")][:12]
        if not scenes:
            raise EvrenError("senaryo boş geldi, tekrar deneyin")
        for s in scenes:
            s["narration"] = re.sub(r"[*#_`>\[\]]", "", s["narration"]).strip()
        imgs: list[bytes] = []
        if url and frames:
            try:
                for fr in await T.ytdlp_frames(url, len(scenes)):
                    imgs.append(base64.b64decode(fr.split("base64,", 1)[1]))
            except Exception:
                imgs = []
        res = await make_video(scenes, plan.get("title") or title, voice, format, imgs)
        res.update({"title": plan.get("title") or title, "model": used, "background": "video kareleri" if imgs else "tasarım",
                    "script": "\n".join(f"{i + 1}. {s.get('heading', '')}: {s['narration']}" for i, s in enumerate(scenes))})
        return res

    @m.tool()
    async def tube_search(
        query: str,
        n: Annotated[int, Field(description="Sonuç sayısı (1-25)")] = 10,
        order: Annotated[str, Field(description="relevance | viewCount | date | rating")] = "relevance",
        days: Annotated[int | None, Field(description="Yalnız son N günde yayınlananlar")] = None,
        region: str = "TR",
        analyze: Annotated[bool, Field(description="true: sonuçları yorumlar (hangi açı tutuyor, boşluklar)")] = False,
    ) -> str:
        """YouTube'da arar (resmî API): başlık, kanal, tarih, süre, izlenme/beğeni/yorum tablosu.
        Bulduğun linki tube_digest/tube_video'ya verebilirsin. Arama başına 100 kota birimi harcar."""
        _need_key()
        import datetime as dt
        params: dict[str, Any] = {"part": "snippet", "type": "video", "q": query, "maxResults": max(1, min(n, 25)),
                                  "order": order, "regionCode": region}
        if days:
            params["publishedAfter"] = (dt.datetime.utcnow() - dt.timedelta(days=days)).strftime("%Y-%m-%dT%H:%M:%SZ")
        d = await T.yt_api("search", **params)
        ids = [it["id"]["videoId"] for it in d.get("items", []) if it["id"].get("videoId")]
        if not ids:
            return "sonuç yok"
        vs = await _videos(ids)
        vs.sort(key=lambda v: ids.index(v["id"]))
        out = f"**\"{query}\"** için {len(vs)} video:\n\n" + _table(vs)
        if analyze:
            text, used = await T._llm("YouTube arama sonuçlarını analiz et: hangi başlık/açı/süre en çok izleniyor, "
                                      "ortak kalıplar, doldurulmamış boşluklar ve bu konuda yeni video çekecek birine "
                                      "3 somut fikir. Türkçe, kısa.", out, False, 2000)
            out += f"\n\n**Analiz** ({used}):\n{text}"
        return out

    @m.tool()
    async def tube_channel(
        channel: Annotated[str, Field(description="@kullanıcıadı, kanal linki, UC… kimliği, kanal adı ya da kanalın bir video linki")],
        n: Annotated[int, Field(description="İncelenecek son video sayısı (5-50)")] = 20,
        analyze: bool = True,
    ) -> str:
        """Kanal karnesi (resmî API): abone/izlenme, son videoların performans tablosu, ortalama ve medyan
        izlenme, en iyi ve en kötü videolar, yükleme sıklığı ve (analyze) neyin işe yaradığına dair yorum."""
        _need_key()
        cid = await _resolve_channel(channel)
        d = await T.yt_api("channels", part="snippet,statistics,contentDetails", id=cid)
        if not d.get("items"):
            raise EvrenError("kanal bulunamadı")
        ch = d["items"][0]
        st, sn = ch.get("statistics", {}), ch["snippet"]
        up = ch["contentDetails"]["relatedPlaylists"]["uploads"]
        p = await T.yt_api("playlistItems", part="contentDetails", playlistId=up, maxResults=max(5, min(n, 50)))
        ids = [it["contentDetails"]["videoId"] for it in p.get("items", [])]
        vs = await _videos(ids)
        vs.sort(key=lambda v: v["published"], reverse=True)
        views = sorted(v["views"] for v in vs) or [0]
        med = views[len(views) // 2]
        avg = sum(views) // len(views)
        gaps = []
        import datetime as dt
        dates = [dt.date.fromisoformat(v["published"]) for v in vs]
        for a, b in zip(dates, dates[1:]):
            gaps.append((a - b).days)
        shorts = sum(1 for v in vs if v["duration_s"] and v["duration_s"] <= 60)
        best = max(vs, key=lambda v: v["views"]) if vs else None
        worst = min(vs, key=lambda v: v["views"]) if vs else None
        head = (f"## {sn['title']}\n{sn.get('customUrl', '')} · kuruluş {sn['publishedAt'][:10]} · ülke {sn.get('country', '?')}\n\n"
                f"- Abone: {_n(int(st.get('subscriberCount', 0)))} · Toplam izlenme: {_n(int(st.get('viewCount', 0)))} · "
                f"Video: {_n(int(st.get('videoCount', 0)))}\n"
                f"- Son {len(vs)} video: ortalama {_n(avg)} · medyan {_n(med)} izlenme · Shorts: {shorts}\n")
        if gaps:
            head += f"- Yükleme aralığı: ortalama {sum(gaps) / len(gaps):.1f} gün\n"
        if best:
            head += f"- En iyi: [{best['title']}]({best['url']}) ({_n(best['views'])})\n"
            head += f"- En zayıf: [{worst['title']}]({worst['url']}) ({_n(worst['views'])})\n"
        out = head + "\n" + _table(vs)
        if analyze:
            text, used = await T._llm(
                "Bir YouTube kanalının son videolarının verisini analiz et: hangi konu/başlık kalıbı/süre medyanın üstünde "
                "performans gösteriyor, hangileri altında, yükleme düzeni, Shorts etkisi, kanalın güçlü/zayıf yanları ve "
                "5 somut öneri (bir sonraki video fikirleri dahil). Sayılara dayan. Türkçe.",
                out + f"\n\nKANAL AÇIKLAMASI: {sn.get('description', '')[:2000]}", False, 3000)
            out += f"\n\n**Kanal karnesi** ({used}):\n{text}"
        return out

    @m.tool()
    async def tube_seo(
        url: T.URL,
        language: str = "Türkçe",
        transcript_text: T.TRANSCRIPT = None,
    ) -> str:
        """Yaratıcılar için yayın paketi: YouTube bölüm zaman damgaları, 5 başlık önerisi (merak/fayda/rakam),
        açıklama metni, 15 etiket, 3 kapak (thumbnail) yazısı, 3 Shorts kancası ve sabitlenecek yorum."""
        doc = await T.gather(url, True, 40, None, transcript_text)
        sys_ = (f"Bir YouTube yaratıcısının yayın asistanısın. Cevap dili: {language}. Ver:\n"
                "1) BÖLÜMLER: 00:00 ile başlayan, YouTube açıklamasına yapıştırılabilir zaman damgaları "
                "(döküm yoksa açıklamadaki bölümleri kullan, yoksa 'döküm olmadan bölüm üretilemez' de)\n"
                "2) 5 BAŞLIK önerisi (en fazla 70 karakter; merak, fayda, rakam ve tartışma açılarından)\n"
                "3) AÇIKLAMA: ilk 2 satırı kancalı, 120-200 kelime\n4) 15 ETİKET (virgülle)\n"
                "5) 3 KAPAK YAZISI (en fazla 4 kelime)\n6) 3 SHORTS KANCASI (zaman damgasıyla hangi kesit)\n"
                "7) SABİTLENECEK YORUM (izleyiciyi konuşturacak bir soru)\n"
                "Mevcut başlık ve yorumlardan izleyicinin neyi merak ettiğini çıkar. Uydurma bilgi ekleme.")
        text, used = await T._llm(sys_, T.render(doc, 40), False, 3500)
        return f"[{(doc.get('meta') or {}).get('title') or url} · model: {used}]\n{text}"
