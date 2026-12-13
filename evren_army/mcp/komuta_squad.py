"""komuta birliği: yönetim panelinin tamamı MCP araçları olarak (yalnız yönetici / komuta yetkili kişi).

/ordu içinde YER ALMAZ; ayrı uç: /komuta/mcp. Yetki hem bağlantıda (PersonAuth) hem her araçta denetlenir.
"""
from __future__ import annotations

from typing import Annotated, Any

from pydantic import Field

from mcp.server.fastmcp import FastMCP

from .. import auth, komuta
from .common import CALLER_COMMAND, CALLER_NAME, EvrenError, write

KISI = Annotated[str, Field(description="Kişi adı, id'si ya da adının bir parçası")]
DESC = "Yönetim: kişiler, token, izin, kota, ayarlar, EVREN anahtarları, şartlar ve sözlü komut (yalnız yönetici)"


def _guard() -> str:
    if not CALLER_COMMAND.get():
        raise EvrenError("komuta yalnız yöneticiye ve panelden komuta yetkisi verilmiş kişilere açık")
    return f"komuta:{CALLER_NAME.get() or 'admin'}"


async def _op(_op_name: str, /, **args) -> Any:
    actor = _guard()
    try:
        return await komuta.run_op(_op_name, {k: v for k, v in args.items() if v is not None}, actor)
    except komuta.KomutaError as e:
        raise EvrenError(str(e)) from None


def _meta() -> tuple[list[str], list[str]]:
    from .squads import SQUADS
    return list(komuta.KNOWN_MODELS), list(SQUADS)


def register_komuta(m: FastMCP) -> None:
    @m.tool()
    async def komut(
        istek: Annotated[str, Field(description="Panelde yapmak istediğin şey, düz Türkçe. Örn: 'duygu için ofis ve kasif "
                                                "birliklerini aç, günlük limiti 500 bin yap', 'kim bugün en çok token harcadı?', "
                                                "'test ile başlayan kişileri sil'")],
        onay: Annotated[bool, Field(description="Geri alınamaz adımlar (silme, token yenileme, anahtar, şart kabulü) için true")] = False,
    ) -> str:
        """Sözlü yönetim: isteği panel işlemlerine çevirip uygular. Geri alınamaz adımlarda önce planı gösterir;
        aynı isteği onay=true ile tekrar gönderince uygular."""
        actor = _guard()
        models, squads = _meta()

        async def llm(system: str, user: str) -> str:
            return (await write(system, user, 1500, profile="quality", json_mode=True, timeout="120"))[0]

        res = await komuta.command(istek, actor, llm, confirm=onay, models=models, squads=squads)
        return res.text

    @m.tool()
    async def kisiler() -> list[dict]:
        """Tüm kişiler: durum, izinler, bugünkü kullanım, nezaket, güvenli mod, anahtar ipucu."""
        return await _op("kisiler")

    @m.tool()
    async def kisi(kisi: KISI) -> dict:
        """Tek kişinin ayrıntısı."""
        return await _op("kisi", kisi=kisi)

    @m.tool()
    async def kisi_ekle(name: str, note: str = "", max_profile: str = "quality", allowed_models: str = "*",
                        allowed_squads: str = "*", daily_tokens: int = 0,
                        safe_mode: Annotated[str, Field(description="genel | acik | kapali")] = "genel",
                        mood_exempt: bool = False, require_own_key: bool = False) -> dict:
        """Yeni kişi + token (token yalnız bir kez gösterilir)."""
        return await _op("kisi_ekle", name=name, note=note, max_profile=max_profile, allowed_models=allowed_models,
                         allowed_squads=allowed_squads, daily_tokens=daily_tokens, safe_mode=safe_mode,
                         mood_exempt=mood_exempt, require_own_key=require_own_key)

    @m.tool()
    async def kisi_guncelle(kisi: KISI, alanlar: Annotated[dict, Field(description=(
            "Değişecek alanlar: note, active, max_profile, allowed_models, allowed_squads, daily_tokens, "
            "mood_exempt, require_own_key, safe_mode"))]) -> dict:
        """Kişinin izin, limit ve ayarlarını değiştirir (komuta yetkisi buradan verilemez)."""
        return await _op("kisi_guncelle", kisi=kisi, alanlar=alanlar)

    @m.tool()
    async def kisi_durdur(kisi: KISI) -> dict:
        """Kişinin token'ını devre dışı bırakır."""
        return await _op("kisi_durdur", kisi=kisi)

    @m.tool()
    async def kisi_ac(kisi: KISI) -> dict:
        """Durdurulmuş kişiyi açar."""
        return await _op("kisi_ac", kisi=kisi)

    @m.tool()
    async def token_yenile(kisi: KISI, onay: bool = False) -> dict:
        """Token'ı yeniler; eskisi hemen geçersiz olur. onay=true gerekir."""
        if not onay:
            return {"onay_gerekli": True, "not": "Eski token hemen geçersiz olur. Uygulamak için onay=true gönder."}
        return await _op("token_yenile", kisi=kisi)

    @m.tool()
    async def kisi_sil(kisi: KISI, onay: bool = False) -> dict:
        """Kişiyi kalıcı siler. onay=true gerekir."""
        if not onay:
            return {"onay_gerekli": True, "not": "Kişi kalıcı olarak silinir. Uygulamak için onay=true gönder."}
        return await _op("kisi_sil", kisi=kisi)

    @m.tool()
    async def nezaket_sifirla(kisi: KISI) -> dict:
        """Nezaket puanını 100 yapar, ceza süresini kaldırır."""
        return await _op("nezaket_sifirla", kisi=kisi)

    @m.tool()
    async def kullanim(gun: int = 7, kisi: str | None = None) -> dict:
        """Kişi ve model bazında token kullanımı."""
        return await _op("kullanim", gun=gun, kisi=kisi)

    @m.tool()
    async def denetim(adet: int = 20) -> list[dict]:
        """Denetim kaydı: kim, ne zaman, ne yaptı."""
        return await _op("denetim", adet=adet)

    @m.tool()
    async def uslup_olaylari(adet: int = 20) -> list[dict]:
        """Üslup muhafızı olayları."""
        return await _op("uslup_olaylari", adet=adet)

    @m.tool()
    async def ayarlar() -> dict:
        """Genel ayarlar: üslup muhafızı, ceza süresi, güvenli mod."""
        return await _op("ayarlar")

    @m.tool()
    async def ayar_degistir(ayarlar: Annotated[dict, Field(description="Ayar -> değer. Anahtarlar: " + ", ".join(auth.SETTING_DEFAULTS))]) -> dict:
        """Genel ayarları değiştirir."""
        return await _op("ayar_degistir", ayarlar=ayarlar)

    @m.tool()
    async def anahtar_durumu() -> dict:
        """Varsayılan ve kişisel EVREN anahtarlarının durumu (yalnız ipucu)."""
        return await _op("anahtar_durumu")

    @m.tool()
    async def anahtar_ayarla(hedef: Annotated[str, Field(description="default ya da kişi adı")],
                             anahtar: Annotated[str | None, Field(description="EVREN API anahtarı; boş bırakılırsa kaldırılır")] = None,
                             onay: bool = False) -> dict:
        """EVREN anahtarı tanımlar/kaldırır (önce EVREN'de doğrulanır). onay=true gerekir."""
        if not onay:
            return {"onay_gerekli": True, "not": "Anahtar değişince o hedefin tüm istekleri etkilenir. onay=true gönder."}
        return await _op("anahtar_ayarla", hedef=hedef, anahtar=anahtar)

    @m.tool()
    async def sartlar(hedef: str = "default") -> dict:
        """EVREN kullanım şartlarının kabul durumu."""
        return await _op("sartlar", hedef=hedef)

    @m.tool()
    async def sartlari_kabul(hedef: str = "default", onay: bool = False) -> dict:
        """EVREN kullanım şartlarını o anahtar adına kabul eder. onay=true gerekir."""
        if not onay:
            return {"onay_gerekli": True, "not": "Şartlar anahtar sahibi adına kabul edilir. onay=true gönder."}
        return await _op("sartlari_kabul", hedef=hedef)

    @m.tool()
    async def evren_kota(hedef: str = "default") -> dict:
        """EVREN hesabının kota durumu."""
        return await _op("kota", hedef=hedef)
