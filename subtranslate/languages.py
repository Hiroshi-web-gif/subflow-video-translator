"""Language mapping, script-aware offline detection, FLORES-200 & Tesseract codes."""

from __future__ import annotations

import re
import py3langid

# Extensive ISO-639 -> NLLB-200 FLORES-200 codes (all languages supported -> Thai)
ISO_TO_FLORES: dict[str, str] = {
    "th": "tha_Thai",
    "en": "eng_Latn",
    "zh": "zho_Hans",
    "zh-cn": "zho_Hans",
    "zh-hans": "zho_Hans",
    "zh-sg": "zho_Hans",
    "zh-tw": "zho_Hant",
    "zh-hk": "zho_Hant",
    "zh-hant": "zho_Hant",
    "yue": "yue_Hant",
    "ja": "jpn_Jpan",
    "ko": "kor_Hang",
    "vi": "vie_Latn",
    "id": "ind_Latn",
    "ms": "zsm_Latn",
    "tl": "tgl_Latn",
    "fil": "tgl_Latn",
    "my": "mya_Mymr",
    "km": "khm_Khmr",
    "lo": "lao_Laoo",
    "fr": "fra_Latn",
    "de": "deu_Latn",
    "es": "spa_Latn",
    "pt": "por_Latn",
    "it": "ita_Latn",
    "nl": "nld_Latn",
    "ru": "rus_Cyrl",
    "uk": "ukr_Cyrl",
    "pl": "pol_Latn",
    "cs": "ces_Latn",
    "sk": "slk_Latn",
    "ro": "ron_Latn",
    "bg": "bul_Cyrl",
    "hr": "hrv_Latn",
    "sr": "srp_Cyrl",
    "sl": "slv_Latn",
    "hu": "hun_Latn",
    "el": "ell_Grek",
    "tr": "tur_Latn",
    "sv": "swe_Latn",
    "no": "nob_Latn",
    "nb": "nob_Latn",
    "da": "dan_Latn",
    "fi": "fin_Latn",
    "is": "isl_Latn",
    "et": "est_Latn",
    "lv": "lvs_Latn",
    "lt": "lit_Latn",
    "ar": "arb_Arab",
    "he": "heb_Hebr",
    "fa": "pes_Arab",
    "ur": "urd_Arab",
    "hi": "hin_Deva",
    "bn": "ben_Beng",
    "pa": "pan_Guru",
    "gu": "guj_Gujr",
    "mr": "mar_Deva",
    "ta": "tam_Taml",
    "te": "tel_Telu",
    "kn": "kan_Knda",
    "ml": "mal_Maly",
    "si": "sin_Sinh",
    "ne": "npi_Deva",
    "ka": "kat_Geor",
    "hy": "hye_Armn",
    "az": "azj_Latn",
    "kk": "kaz_Cyrl",
    "uz": "uzn_Latn",
    "mn": "khk_Cyrl",
    "sw": "swh_Latn",
    "af": "afr_Latn",
    "am": "amh_Ethi",
    "eu": "eus_Latn",
    "ca": "cat_Latn",
    "gl": "glg_Latn",
    "cy": "cym_Latn",
    "ga": "gle_Latn",
    "la": "lat_Latn",
    "eo": "epo_Latn",
    "jv": "jav_Latn",
    "su": "sun_Latn",
    "ceb": "ceb_Latn",
    "war": "war_Latn",
    "bo": "bod_Tibt",
    "be": "bel_Cyrl",
    "mk": "mkd_Cyrl",
    "sq": "als_Latn",
    "bs": "bos_Latn",
    "mt": "mlt_Latn",
    "ht": "hat_Latn",
    "yo": "yor_Latn",
    "ig": "ibo_Latn",
    "zu": "zul_Latn",
    "xh": "xho_Latn",
    "ha": "hau_Latn",
    "so": "som_Latn",
}

# ISO -> Tesseract language pack name (matches installed packs & fallbacks)
ISO_TO_TESSERACT: dict[str, str] = {
    "en": "eng",
    "zh": "chi_sim+eng",
    "zh-cn": "chi_sim+eng",
    "zh-hans": "chi_sim+eng",
    "zh-tw": "chi_tra+eng",
    "zh-hk": "chi_tra+eng",
    "zh-hant": "chi_tra+eng",
    "ja": "jpn+eng",
    "ko": "kor+eng",
    "th": "tha+eng",
    "ru": "rus+eng",
    "fr": "fra+eng",
    "de": "deu+eng",
    "es": "spa+eng",
    "vi": "vie+eng",
    "pt": "por+eng",
    "it": "ita+eng",
    "id": "ind+eng",
    "ms": "msa+eng",
    "ar": "ara+eng",
    "hi": "hin+eng",
}

# Languages natively recognized accurately by RapidOCR PP-OCRv4 default models
RAPIDOCR_NATIVE_LANGS = {"zh", "zh-cn", "zh-hans", "zh-tw", "zh-hant", "en"}

# Characters that distinguish Traditional Chinese from Simplified Chinese
_TRAD_HINTS = set(
    "這個為來們說時會學國發對產經機現關長問實義體點車書開進總電網聽見買賣紅綠藍黑風飛馬鳥龍魚點頭臉齒龜"
    "這們樣動覺歡無與還麼師該當處萬業進實頭體問長開關話錯點"
)
_SIMP_HINTS = set(
    "这个为来们说时会学国发对产经机现关长问实义体点车书开进总电网听见买卖红绿蓝黑风飞马鸟龙鱼点头脸齿龟"
    "这样动觉欢无与还么师该当处万业进实头体问长开关话错点"
)

# Languages without spaces between words (shorter line length limits for subtitles)
CJK_OR_NO_SPACE_LANGS = {"zh", "zh-cn", "zh-hans", "zh-tw", "zh-hant", "ja", "th", "lo", "km", "my"}

# Display list for Web UI dropdown
SUPPORTED_LANGUAGES: list[dict[str, str]] = [
    {"code": "auto", "label": "ตรวจจับอัตโนมัติ (ทุกภาษา)", "native": "Auto Detect"},
    {"code": "th", "label": "ไทย (Thai)", "native": "ไทย"},
    {"code": "en", "label": "อังกฤษ (English)", "native": "English"},
    {"code": "zh", "label": "จีนตัวย่อ (Chinese Simplified)", "native": "简体中文"},
    {"code": "zh-tw", "label": "จีนตัวเต็ม (Chinese Traditional)", "native": "繁體中文"},
    {"code": "ja", "label": "ญี่ปุ่น (Japanese)", "native": "日本語"},
    {"code": "ko", "label": "เกาหลี (Korean)", "native": "한국어"},
    {"code": "vi", "label": "เวียดนาม (Vietnamese)", "native": "Tiếng Việt"},
    {"code": "id", "label": "อินโดนีเซีย (Indonesian)", "native": "Bahasa Indonesia"},
    {"code": "ms", "label": "มาเลย์ (Malay)", "native": "Bahasa Melayu"},
    {"code": "tl", "label": "ฟิลิปปินส์ / ตากาล็อก (Tagalog)", "native": "Filipino"},
    {"code": "my", "label": "เมียนมา (Burmese)", "native": "မြန်မာ"},
    {"code": "km", "label": "เขมร (Khmer)", "native": "ខ្មែរ"},
    {"code": "lo", "label": "ลาว (Lao)", "native": "ລາວ"},
    {"code": "fr", "label": "ฝรั่งเศส (French)", "native": "Français"},
    {"code": "de", "label": "เยอรมัน (German)", "native": "Deutsch"},
    {"code": "es", "label": "สเปน (Spanish)", "native": "Español"},
    {"code": "pt", "label": "โปรตุเกส (Portuguese)", "native": "Português"},
    {"code": "it", "label": "อิตาลี (Italian)", "native": "Italiano"},
    {"code": "nl", "label": "ดัตช์ (Dutch)", "native": "Nederlands"},
    {"code": "ru", "label": "รัสเซีย (Russian)", "native": "Русский"},
    {"code": "uk", "label": "ยูเครน (Ukrainian)", "native": "Українська"},
    {"code": "pl", "label": "โปแลนด์ (Polish)", "native": "Polski"},
    {"code": "tr", "label": "ตุรกี (Turkish)", "native": "Türkçe"},
    {"code": "ar", "label": "อาหรับ (Arabic)", "native": "العربية"},
    {"code": "hi", "label": "ฮินดี (Hindi)", "native": "हिन्दी"},
    {"code": "he", "label": "ฮีบรู (Hebrew)", "native": "עברית"},
    {"code": "fa", "label": "เปอร์เซีย (Persian)", "native": "فارسی"},
    {"code": "ur", "label": "อูรดู (Urdu)", "native": "اردو"},
    {"code": "bn", "label": "เบงกาลี (Bengali)", "native": "বাংলা"},
    {"code": "ta", "label": "ทมิฬ (Tamil)", "native": "தமிழ்"},
    {"code": "sv", "label": "สวีเดน (Swedish)", "native": "Svenska"},
    {"code": "no", "label": "นอร์เวย์ (Norwegian)", "native": "Norsk"},
    {"code": "da", "label": "เดนมาร์ก (Danish)", "native": "Dansk"},
    {"code": "fi", "label": "ฟินแลนด์ (Finnish)", "native": "Suomi"},
    {"code": "cs", "label": "เช็ก (Czech)", "native": "Čeština"},
    {"code": "el", "label": "กรีก (Greek)", "native": "Ελληνικά"},
    {"code": "ro", "label": "โรมาเนีย (Romanian)", "native": "Română"},
    {"code": "hu", "label": "ฮังการี (Hungarian)", "native": "Magyar"},
]


_RE_KANA = re.compile(r"[\u3040-\u30ff\u31f0-\u31ff]")
_RE_HANGUL = re.compile(r"[\uac00-\ud7af\u1100-\u11ff\u3130-\u318f]")
_RE_THAI = re.compile(r"[\u0e00-\u0e7f]")
_RE_HAN = re.compile(r"[\u4e00-\u9fff\u3400-\u4dbf]")
_RE_ARABIC = re.compile(r"[\u0600-\u06ff]")
_RE_HEBREW = re.compile(r"[\u0590-\u05ff]")
_RE_DEVANAGARI = re.compile(r"[\u0900-\u097f]")
_RE_CYRILLIC = re.compile(r"[\u0400-\u04ff]")
_RE_GREEK = re.compile(r"[\u0370-\u03ff]")
_RE_MYANMAR = re.compile(r"[\u1000-\u109f]")
_RE_KHMER = re.compile(r"[\u1780-\u17ff]")
_RE_LAO = re.compile(r"[\u0e80-\u0eff]")
_RE_BENGALI = re.compile(r"[\u0980-\u09ff]")
_RE_TAMIL = re.compile(r"[\u0b80-\u0bff]")
_RE_VIET_DIACRITICS = re.compile(
    r"[ăđơưĂĐƠƯảạắằẳẵặấầẩẫậẻẽẹếềểễệỉĩịỏọốồổỗộớờởỡợủũụứừửữựỳỷỹỵ"
    r"ẢẠẮẰẲẴẶẤẦẨẪẬẺẼẸẾỀỂỄỆỈĨỊỎỌỐỒỔỖỘỚỜỞỠỢỦŨỤỨỪỬỮỰỲỶỸỴ]"
)


def normalize_lang_code(code: str | None) -> str:
    if not code:
        return "auto"
    c = code.strip().lower().replace("_", "-")
    aliases = {
        "auto": "auto",
        "chinese": "zh",
        "zh-chs": "zh",
        "zh-cht": "zh-tw",
        "cmn": "zh",
        "jp": "ja",
        "kr": "ko",
        "eng": "en",
        "tha": "th",
        "vie": "vi",
        "rus": "ru",
        "fra": "fr",
        "fre": "fr",
        "deu": "de",
        "ger": "de",
        "spa": "es",
    }
    return aliases.get(c, c)


def _guess_zh_script(text: str) -> str:
    trad_hits = sum(1 for ch in text if ch in _TRAD_HINTS and ch not in _SIMP_HINTS)
    simp_hits = sum(1 for ch in text if ch in _SIMP_HINTS and ch not in _TRAD_HINTS)
    return "zh-tw" if trad_hits > simp_hits else "zh"


def detect_text_language(text: str, hint: str = "auto") -> str:
    """Detect ISO language code with deterministic script checks before statistical fallback."""
    norm_hint = normalize_lang_code(hint)
    if norm_hint != "auto" and norm_hint in ISO_TO_FLORES:
        return norm_hint

    sample = (text or "").strip()
    if not sample:
        return "en"

    # Script fast-path: extremely reliable even for 2-3 character subtitles
    if _RE_KANA.search(sample):
        return "ja"
    if _RE_HANGUL.search(sample):
        return "ko"
    if _RE_THAI.search(sample):
        return "th"
    if _RE_LAO.search(sample):
        return "lo"
    if _RE_KHMER.search(sample):
        return "km"
    if _RE_MYANMAR.search(sample):
        return "my"
    if _RE_HAN.search(sample):
        return _guess_zh_script(sample)
    if _RE_ARABIC.search(sample):
        return "ar"
    if _RE_HEBREW.search(sample):
        return "he"
    if _RE_DEVANAGARI.search(sample):
        return "hi"
    if _RE_BENGALI.search(sample):
        return "bn"
    if _RE_TAMIL.search(sample):
        return "ta"
    if _RE_GREEK.search(sample):
        return "el"
    if _RE_VIET_DIACRITICS.search(sample):
        return "vi"

    # Use py3langid for Latin / Cyrillic / ambiguous scripts
    try:
        lang, _score = py3langid.classify(sample)
        lang_norm = normalize_lang_code(lang)
        if lang_norm in ISO_TO_FLORES:
            return lang_norm
    except Exception:
        pass

    if _RE_CYRILLIC.search(sample):
        return "ru"
    return "en"


def to_flores_code(lang: str, sample_text: str = "") -> str:
    """Convert ISO language code (or 'auto') to NLLB-200 FLORES-200 token."""
    norm = normalize_lang_code(lang)
    if norm == "auto":
        norm = detect_text_language(sample_text, hint="auto")
    if norm in ISO_TO_FLORES:
        return ISO_TO_FLORES[norm]
    base = norm.split("-")[0]
    if base in ISO_TO_FLORES:
        return ISO_TO_FLORES[base]
    # Already a FLORES code?
    if "_" in lang and len(lang) == 8:
        return lang
    return "eng_Latn"


def to_tesseract_lang(lang: str) -> str:
    """Map ISO code to installed Tesseract language pack specification."""
    norm = normalize_lang_code(lang)
    if norm in ISO_TO_TESSERACT:
        return ISO_TO_TESSERACT[norm]
    base = norm.split("-")[0]
    if base in ISO_TO_TESSERACT:
        return ISO_TO_TESSERACT[base]
    return "eng"


def to_whisper_lang(lang: str) -> str | None:
    """Convert UI language code to Whisper-compatible language code (None = auto-detect)."""
    norm = normalize_lang_code(lang)
    if norm == "auto":
        return None
    if norm.startswith("zh"):
        return "zh"
    return norm.split("-")[0]
