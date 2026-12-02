"""Small offline language hints and fixed escalation translations."""

from __future__ import annotations

ENGLISH_ESCALATION = (
    "I’m sorry, but I can’t find reliable help-centre guidance for this yet. "
    "Please contact a support agent for help."
)

ESCALATIONS: dict[str, str] = {
    "ar": (
        "عذرًا، لا أجد إرشادات موثوقة في مركز المساعدة لحل هذه المشكلة. "
        "يُرجى التواصل مع أحد موظفي الدعم للمساعدة."
    ),
    "de": (
        "Es tut mir leid, aber ich finde dazu keine verlässlichen Informationen im Hilfe-Center. "
        "Bitte wenden Sie sich an den Support."
    ),
    "el": (
        "Λυπάμαι, αλλά δεν βρίσκω αξιόπιστες οδηγίες στο κέντρο βοήθειας για αυτό. "
        "Επικοινωνήστε με την ομάδα υποστήριξης."
    ),
    "es": (
        "Lo siento, no encuentro información fiable en el centro de ayuda para resolver esto. "
        "Por favor, contacta con un agente de soporte."
    ),
    "fr": (
        "Je suis désolé, mais je ne trouve pas d’informations fiables dans le centre d’aide "
        "pour résoudre ce problème. Veuillez contacter le support."
    ),
    "he": (
        "מצטערים, לא מצאתי במרכז העזרה מידע אמין שיכול לפתור את הבעיה. "
        "אפשר לפנות לנציג תמיכה לקבלת עזרה."
    ),
    "hi": (
        "खेद है, मुझे इसका समाधान करने के लिए सहायता केंद्र में विश्वसनीय जानकारी नहीं मिली। "
        "कृपया सहायता एजेंट से संपर्क करें।"
    ),
    "hi-Latn": (
        "Maaf kijiye, mujhe help centre mein is sawal ka pakka jawab nahi mila. "
        "Kripya support agent se madad lein."
    ),
    "id": (
        "Maaf, saya tidak menemukan panduan yang dapat diandalkan di pusat bantuan untuk "
        "masalah ini. Silakan hubungi agen dukungan."
    ),
    "it": (
        "Mi dispiace, ma non trovo indicazioni affidabili nel centro assistenza per risolvere "
        "il problema. Contatta il supporto per ricevere aiuto."
    ),
    "ja": (
        "申し訳ありませんが、この問題を解決するための信頼できるヘルプセンターの情報が見つかりません。"
        "サポート担当者にお問い合わせください。"
    ),
    "ko": (
        "죄송합니다. 이 문제를 해결할 수 있는 신뢰할 만한 도움말을 찾지 못했습니다. "
        "지원 담당자에게 문의해 주세요."
    ),
    "nl": (
        "Sorry, ik kan hierover geen betrouwbare informatie in het helpcentrum vinden. "
        "Neem contact op met een supportmedewerker voor hulp."
    ),
    "pt": (
        "Lamento, mas não encontrei orientações confiáveis na central de ajuda para resolver "
        "isso. Entre em contato com o suporte para obter ajuda."
    ),
    "ru": (
        "К сожалению, в справочном центре нет надежной информации для решения этой проблемы. "
        "Обратитесь за помощью в службу поддержки."
    ),
    "th": (
        "ขออภัย ฉันไม่พบคำแนะนำที่เชื่อถือได้ในศูนย์ช่วยเหลือสำหรับเรื่องนี้ โปรดติดต่อเจ้าหน้าที่ฝ่ายสนับสนุนเพื่อขอความช่วยเหลือ"
    ),
    "tr": (
        "Üzgünüm, bu sorunu çözmek için yardım merkezinde güvenilir bir bilgi bulamadım. "
        "Yardım için lütfen destek ekibiyle iletişime geçin."
    ),
    "uk": (
        "На жаль, у довідковому центрі немає надійної інформації для вирішення цієї проблеми. "
        "Зверніться по допомогу до служби підтримки."
    ),
    "zh": ("很抱歉，我在帮助中心找不到解决此问题的可靠信息。请联系支持人员寻求帮助。"),
}

_WORD_MARKERS: dict[str, tuple[str, ...]] = {
    "de": (" bitte ", " konto ", " bestellung ", " ich ", " nicht ", " mein "),
    "el": (" παρακαλώ ", " λογαριασμό ", " δεν ", " χρειάζομαι "),
    "es": (
        " por favor ",
        " pedido ",
        " envío ",
        " envio ",
        " actualizado ",
        " solicita ",
        " información ",
        " informacion ",
        " entrega ",
        " factura ",
        " necesito ",
        " cliente ",
        " no he recibido ",
    ),
    "hi-Latn": (
        " mujhe ", " mera ", " meri ", " hai ", " hain ", " kaise ", " karna ",
        " chahiye ", " ek teammate ", " ko ", " se ", " mein ",
    ),
    "fr": (
        " bonjour ",
        " merci ",
        " s’il vous plaît ",
        " commande ",
        " livraison ",
        " je ",
        " vous ",
    ),
    "id": (" tolong ", " pesanan ", " akun ", " saya ", " tidak "),
    "it": (" per favore ", " grazie ", " ordine ", " fattura ", " non ", " bisogno "),
    "nl": (" alsjeblieft ", " bestelling ", " rekening ", " niet ", " mijn "),
    "pt": (" por favor ", " pedido ", " entrega ", " preciso ", " não ", " minha "),
    "ru": (" пожалуйста ", " заказ ", " аккаунт ", " не ", " мой "),
    "th": (" กรุณา ", " คำสั่งซื้อ ", " บัญชี ", " ไม่ "),
    "tr": (" lütfen ", " sipariş ", " hesap ", " değil ", " benim "),
    "uk": (" будь ласка ", " замовлення ", " обліковий запис ", " не "),
}

_LANGUAGE_ALIASES = {
    "english": "en",
    "spanish": "es",
    "hindi": "hi",
    "hinglish": "hi-Latn",
}


def normalize_language_code(language: str) -> str:
    """Normalize common language names and BCP 47 tags to stable language codes."""
    normalized = language.strip().replace("_", "-")
    alias = _LANGUAGE_ALIASES.get(normalized.casefold())
    if alias is not None:
        return alias
    parts = normalized.split("-")
    if not parts or not parts[0]:
        return "unknown"
    canonical = [parts[0].lower()]
    for part in parts[1:]:
        if len(part) == 4:
            canonical.append(part.title())
        elif len(part) == 2:
            canonical.append(part.upper())
        else:
            canonical.append(part)
    return "-".join(canonical)


def detect_language(text: str) -> str:
    """Return a best-effort language code without a network call."""
    normalized = f" {text.lower()} "
    if not text.strip():
        return "unknown"

    # Check script-specific languages before lexical markers.
    if any("\u3040" <= char <= "\u30ff" for char in text):
        return "ja"
    if any("\uac00" <= char <= "\ud7af" for char in text):
        return "ko"
    if any("\u4e00" <= char <= "\u9fff" for char in text):
        return "zh"
    if any("\u0600" <= char <= "\u06ff" for char in text):
        return "ar"
    if any("\u0590" <= char <= "\u05ff" for char in text):
        return "he"
    if any("\u0900" <= char <= "\u097f" for char in text):
        return "hi"
    if any("\u0e00" <= char <= "\u0e7f" for char in text):
        return "th"
    if any("\u0370" <= char <= "\u03ff" for char in text):
        return "el"
    if any("\u0400" <= char <= "\u04ff" for char in text):
        if any(char in text.lower() for char in "іїєґ"):
            return "uk"
        return "ru"

    for language, markers in _WORD_MARKERS.items():
        if any(marker in normalized for marker in markers):
            return language
    if any(char in text.lower() for char in "ñ¿¡"):
        return "es"

    # Recognize a few common Latin-script languages from distinct letters.
    distinct_letters = {
        "de": "ß",
        "fr": "œ",
        "pt": "ãõ",
        "tr": "ğışç",
    }
    for language, characters in distinct_letters.items():
        if any(char in text.lower() for char in characters):
            return language
    return "en"


def escalation_for_language(language: str) -> str:
    """Choose a fixed, non-generative escalation in the detected language."""
    return ESCALATIONS.get(language, ENGLISH_ESCALATION)


def language_matches(text: str, language: str) -> bool:
    """Check the generated reply language, skipping very short text and unknown targets."""
    language = normalize_language_code(language)
    if language in ("unknown", "und") or len(text.split()) < 4:
        return True
    target = language.split("-", maxsplit=1)[0].lower()
    detected = detect_language(text)
    if target == "hi" and detected == "hi-Latn":
        return True
    return detected.split("-", maxsplit=1)[0].lower() == target
