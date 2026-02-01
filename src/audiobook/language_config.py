"""
Language configuration for multilingual TTS support
Contains language codes, names, and default sample text for each supported language
"""

# Supported languages dictionary (language_code: language_name)
SUPPORTED_LANGUAGES = {
    "ar": "Arabic",
    "da": "Danish",
    "de": "German",
    "el": "Greek",
    "en": "English",
    "es": "Spanish",
    "fi": "Finnish",
    "fr": "French",
    "he": "Hebrew",
    "hi": "Hindi",
    "it": "Italian",
    "ja": "Japanese",
    "ko": "Korean",
    "ms": "Malay",
    "nl": "Dutch",
    "no": "Norwegian",
    "pl": "Polish",
    "pt": "Portuguese",
    "ru": "Russian",
    "sv": "Swedish",
    "sw": "Swahili",
    "tr": "Turkish",
    "zh": "Chinese",
}

# Default sample text for each language
LANGUAGE_DEFAULT_TEXT = {
    "ar": "في الشهر الماضي، وصلنا إلى معلم جديد بمليارين من المشاهدات على قناتنا على يوتيوب.",
    "da": "Sidste måned nåede vi en ny milepæl med to milliarder visninger på vores YouTube-kanal.",
    "de": "Letzten Monat haben wir einen neuen Meilenstein erreicht: zwei Milliarden Aufrufe auf unserem YouTube-Kanal.",
    "el": "Τον περασμένο μήνα, φτάσαμε σε ένα νέο ορόσημο με δύο δισεκατομμύρια προβολές στο κανάλι μας στο YouTube.",
    "en": "Last month, we reached a new milestone with two billion views on our YouTube channel.",
    "es": "El mes pasado alcanzamos un nuevo hito: dos mil millones de visualizaciones en nuestro canal de YouTube.",
    "fi": "Viime kuussa saavutimme uuden virstanpylvään kahden miljardin katselukerran kanssa YouTube-kanavallamme.",
    "fr": "Le mois dernier, nous avons atteint un nouveau jalon avec deux milliards de vues sur notre chaîne YouTube.",
    "he": "בחודש שעבר הגענו לאבן דרך חדשה עם שני מיליארד צפיות בערוץ היוטיוב שלנו.",
    "hi": "पिछले महीने हमने एक नया मील का पत्थर छुआ: हमारे YouTube चैनल पर दो अरब व्यूज़।",
    "it": "Il mese scorso abbiamo raggiunto un nuovo traguardo: due miliardi di visualizzazioni sul nostro canale YouTube.",
    "ja": "先月、私たちのYouTubeチャンネルで二十億回の再生回数という新たなマイルストーンに到達しました。",
    "ko": "지난달 우리는 유튜브 채널에서 이십억 조회수라는 새로운 이정표에 도달했습니다.",
    "ms": "Bulan lepas, kami mencapai pencapaian baru dengan dua bilion tontonan di saluran YouTube kami.",
    "nl": "Vorige maand bereikten we een nieuwe mijlpaal met twee miljard weergaven op ons YouTube-kanaal.",
    "no": "Forrige måned nådde vi en ny milepæl med to milliarder visninger på YouTube-kanalen vår.",
    "pl": "W zeszłym miesiącu osiągnęliśmy nowy kamień milowy z dwoma miliardami wyświetleń na naszym kanale YouTube.",
    "pt": "No mês passado, alcançámos um novo marco: dois mil milhões de visualizações no nosso canal do YouTube.",
    "ru": "В прошлом месяце мы достигли нового рубежа: два миллиарда просмотров на нашем YouTube-канале.",
    "sv": "Förra månaden nådde vi en ny milstolpe med två miljarder visningar på vår YouTube-kanal.",
    "sw": "Mwezi uliopita, tulifika hatua mpya ya maoni ya bilioni mbili kweny kituo chetu cha YouTube.",
    "tr": "Geçen ay YouTube kanalımızda iki milyar görüntüleme ile yeni bir dönüm noktasına ulaştık.",
    "zh": "上个月，我们达到了一个新的里程碑. 我们的YouTube频道观看次数达到了二十亿次，这绝对令人难以置信。",
}


def get_language_name(language_code: str) -> str:
    """
    Get the full language name from language code
    
    Args:
        language_code (str): ISO language code (e.g., 'en', 'fr', 'ja')
    
    Returns:
        str: Full language name or the code itself if not found
    """
    return SUPPORTED_LANGUAGES.get(language_code.lower(), language_code)


def get_default_text(language_code: str) -> str:
    """
    Get default sample text for a language
    
    Args:
        language_code (str): ISO language code (e.g., 'en', 'fr', 'ja')
    
    Returns:
        str: Sample text in the specified language, or English default if not found
    """
    return LANGUAGE_DEFAULT_TEXT.get(
        language_code.lower(), 
        LANGUAGE_DEFAULT_TEXT["en"]
    )


def is_language_supported(language_code: str) -> bool:
    """
    Check if a language is supported
    
    Args:
        language_code (str): ISO language code to check
    
    Returns:
        bool: True if language is supported, False otherwise
    """
    return language_code.lower() in SUPPORTED_LANGUAGES


def get_language_choices():
    """
    Get list of language choices formatted for Gradio dropdown
    
    Returns:
        list: List of tuples (display_name, language_code)
    """
    return [(f"{name} ({code})", code) for code, name in sorted(SUPPORTED_LANGUAGES.items(), key=lambda x: x[1])]


def get_supported_languages_count() -> int:
    """
    Get the total number of supported languages
    
    Returns:
        int: Number of supported languages
    """
    return len(SUPPORTED_LANGUAGES)
