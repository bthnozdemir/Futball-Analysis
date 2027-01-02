"""Ultra-fast (<1 ms), zero-dependency Turkish & English moderation engine for ICTUS Match Lobby.

Architecture (inspired by 90pixel/kufur-filtresi hard/soft split + ooguz/turkce-kufur-karaliste
+ English profanity dictionaries + Turkish Law 7258 anti-gambling/spam rules):
  1. Invisible-char stripping + Cyrillic/Greek homoglyph folding + Turkish & leetspeak normalization.
  2. Football & harmless Turkish/English whitelist (prevents Scunthorpe false positives like
     'sıkıntı', 'Kasımpaşa', 'Malatyaspor', 'Real Betis', 'Arsenal', 'asist', 'pas', 'analiz').
  3. Two-tier matching:
       - HARD_SUBSTRINGS: severe Turkish & English roots blocked even inside conjugations.
       - SOFT_EXACT_TOKENS: standalone profanity, abbreviations & slurs blocked as isolated tokens.
  4. Split-letter evasion detector ('a m k', 's.i.k', 'o.ç', 'f u c k', 's*kt*r').
  5. 7258 anti-gambling, tipster solicitation, URL, phone & IBAN blocker.
"""

from __future__ import annotations

import re
import unicodedata

# Strip invisible / zero-width / soft-hyphen evasion characters
_INVISIBLE_RE = re.compile(r"[\u200b-\u200f\u202a-\u202e\u2060-\u206f\ufeff\u00ad]")

# Fold Turkish diacritics, leetspeak, and Cyrillic/Greek visual homoglyphs to ASCII lowercase
_CHAR_FOLD = str.maketrans({
    # Turkish
    "ç": "c", "Ç": "c", "ğ": "g", "Ğ": "g", "ı": "i", "İ": "i", "I": "i",
    "ö": "o", "Ö": "o", "ş": "s", "Ş": "s", "ü": "u", "Ü": "u",
    # Leetspeak / symbol substitutions
    "0": "o", "1": "i", "3": "e", "4": "a", "5": "s", "6": "g", "7": "t", "8": "b", "9": "g",
    "@": "a", "$": "s", "!": "i", "|": "i", "€": "e", "£": "e",
    # Cyrillic homoglyphs (а, е, о, р, с, х, у, і, к, м, н, т, в, з, п, д)
    "\u0430": "a", "\u0410": "a",
    "\u0435": "e", "\u0415": "e", "\u0451": "e", "\u0401": "e",
    "\u043e": "o", "\u041e": "o",
    "\u0440": "p", "\u0420": "p",
    "\u0441": "c", "\u0421": "c",
    "\u0445": "x", "\u0425": "x",
    "\u0443": "y", "\u0423": "y",
    "\u0456": "i", "\u0406": "i", "\u0457": "i",
    "\u043a": "k", "\u041a": "k",
    "\u043c": "m", "\u041c": "m",
    "\u043d": "h", "\u041d": "h",
    "\u0442": "t", "\u0422": "t",
    "\u0432": "b", "\u0412": "b",
    # Greek homoglyphs
    "\u03b1": "a", "\u0391": "a",
    "\u03b5": "e", "\u0395": "e",
    "\u03bf": "o", "\u039f": "o",
    "\u03c1": "p", "\u03a1": "p",
    "\u03b9": "i", "\u0399": "i",
    "\u03ba": "k", "\u039a": "k",
    "\u03c4": "t", "\u03a4": "t",
    "\u03c5": "u", "\u03bd": "v",
})

_URL_RE = re.compile(
    r"(https?://|www\.|\b[a-z0-9\-]{2,}\.(com|net|org|xyz|io|me|tr|bet|win|site|club|tv|gg|live|online|vip|top|app)\b"
    r"|t\.me/|wa\.me/|telegram|whatsapp|instagram|discord\.gg|onlyfans|dm\s*at|ozelden\s*yaz|profildeki\s*link)",
    re.IGNORECASE,
)
_CONTACT_RE = re.compile(r"(\+?\d[\d\s\-]{8,}\d|tr\d{2}\s?\d{4}\s?\d{4})", re.IGNORECASE)
_TOKEN_RE = re.compile(r"[A-Za-zÇĞİÖŞÜçğıöşü\u0400-\u04ff\u0370-\u03ff0-9@$!*._\-]+")
_NON_ALPHA_RE = re.compile(r"[^a-z]")
_REPEAT3_RE = re.compile(r"(.)\1{2,}")
_REPEAT2_RE = re.compile(r"(.)\1+")
_USERNAME_RE = re.compile(r"^[a-z0-9_]{3,20}$")

# Safe Turkish/English words & football clubs that share substrings with blocked stems
SAFE_WORDS = frozenset({
    # Turkish everyday & football words
    "sikinti", "sikintili", "sikintisi", "sikintilar", "sikintiyi", "sikintida",
    "sikisti", "sikisma", "sikisik", "sikistirdi", "sikistiriyor", "sikici", "sikildim", "sikilma",
    "siki", "sikica", "sikayet", "sikayetci",
    "kasimpasa", "malatya", "malatyaspor", "maliyet", "maliyeti", "malzeme", "mali",
    "gotur", "goturdu", "goturuyor", "goturmek", "goturecek", "goster", "gosterdi", "gosteriyor",
    "yara", "yarali", "yarar", "yararli", "yaratici", "yaratmak", "yaris", "yarisma", "yaran",
    "tasarim", "tasi", "tasima", "tasiyor", "tasiyan", "tas", "tasa", "tasma",
    "baski", "baskisi", "baskili", "basaksehir", "goztepe", "galatasaray", "fenerbahce",
    "besiktas", "trabzonspor", "konyaspor", "kayserispor", "samsunspor", "antalyaspor",
    "alanyaspor", "eyupspor", "sivasspor", "rizespor", "bodrumspor", "hatayspor", "adanaspor",
    "sakat", "sakatlik", "sakatlandi", "analiz", "analist", "kanal", "kanat", "kanattan",
    "penalti", "final", "sinyal", "oranti", "ama", "aman", "amac", "amaci", "amca", "ambulans",
    "piknik", "piko", "pik", "boka", "boksor", "boks", "sokak", "sokakta", "sokul", "sokuldu",
    "amsterdam", "arsenal", "betis", "realbetis", "assist", "asist", "asisti", "pass", "pas",
    "pasi", "paslasma", "class", "classic", "klasik", "glass", "grass", "mass", "asset",
    "peacock", "hancock", "dickson", "cockburn", "fukuoka", "scunthorpe",
    "stuttgart", "leverkusen", "dortmund", "frankfurt", "leipzig", "bayern", "juventus",
    "fiorentina", "atalanta", "marseille", "anderlecht", "bournemouth", "nottingham",
    "southampton", "birmingham", "portsmouth", "sheffield", "manchester", "liverpool",
    "tottenham", "newcastle", "brighton", "brentford", "villarreal", "sociedad",
})

# Tier 1A (HARD_SUBSTRINGS): unequivocal severe roots blocked anywhere inside a token
HARD_SUBSTRINGS = (
    # Turkish unequivocal severe roots
    "orospu", "orosbu", "orspu", "orospucoc",
    "siktir", "siktr", "sikerim", "sikeyim", "sikeym", "siktim", "siktin",
    "sikiyim", "sikiym", "siktigim", "siktigi", "siktig", "hassiktir", "hasiktir", "hsiktir",
    "sktir", "sktr", "skrim", "skym",
    "amcik", "amcig", "aminakoy", "amnakoy", "amkoy", "aminagod", "aminakod",
    "ananisik", "ananisk", "bacisini", "sulaleni", "ocoglu", "picoglu",
    "yarrak", "yarrag", "yarram", "dalyarak", "dalyarrak",
    "tassak", "tasak", "tasag", "tassag", "dassak", "dasak",
    "gotveren", "gotlek", "gotlalesi",
    "pezevenk", "pzvnk", "pezvnk", "gavat", "ibnelik", "ibneler",
    "kahpe", "kaltak", "kevase", "fahise", "kancik", "surtuk",
    "pustluk", "yavsak", "yavsag", "lavuk", "zibidi", "kopekoglu",
    "serefsiz", "haysiyetsiz", "namussuz", "karaktersiz", "onursuz",
    "gerizekali", "gerizekal", "embesil", "beyinsiz", "dangalak", "andaval",
    "sokayim", "sokaym", "sicarim", "sicayim", "sictim", "sictin",
    "boktan", "zikkim", "gebersin", "geberin", "hayvanoglu", "esekoglu",
    "amq", "mkoy",
    # English severe profanity & slurs
    "motherfuck", "mothafuck", "fuck", "fvck", "phuck",
    "bullshit", "horseshit", "dipshit", "shitty", "shithead", "shitface",
    "asshole", "arsehole", "dumbass", "jackass", "smartass", "fatass",
    "bitch", "biatch", "bastard", "cunt", "whore", "slut", "skank",
    "nigger", "nigga", "faggot", "retard", "retarded", "dickhead", "cocksuck",
    "wanker", "twat", "prick", "scumbag", "douchebag", "blowjob", "handjob",
    "pornhub", "xnxx", "xvideos", "redtube", "brazzers",
)

# Tier 1B (HARD_PREFIXES): Turkish conjugated stems blocked when a word starts with them (zero mid-word false positives!)
HARD_PREFIXES = (
    "sikti", "siker", "sikey", "sikim", "sikin", "sikis", "sikik", "sikko", "sikem",
    "amina", "amini", "amindan", "amk", "ananin", "bacini",
    "gotun", "gotum", "gotu", "picin", "picler", "piclik", "ibne", "ipne", "pust",
    "yarak", "yarag", "boklu", "bokun", "sicti", "sokim", "sokam", "koyayim", "koyim",
    "alcak", "kansiz", "soysuz", "allahsiz", "kitapsiz", "sigir",
)

# Tier 2 (SOFT): standalone profanity, abbreviations, slurs & direct personal insults
SOFT_EXACT_TOKENS = frozenset({
    # Turkish standalone abbreviations & insults
    "amk", "aq", "amq", "mk", "mq", "oc", "sg", "sk", "skm", "skt", "sktr", "am", "sik",
    "pic", "got", "bok", "mal", "salak", "aptal", "ahmak", "budala", "ezik", "adi",
    "pislik", "igrenc", "copcu", "it", "kopek", "esek", "okuz", "hirsiz", "sahtekar",
    "kufur", "oç", "piç", "göt", "puşt", "sürtük", "fahişe", "şerefsiz", "yavşak",
    "siktir", "sikerim", "sikeyim", "amcik", "yarrak", "tassak", "ibne", "kahpe", "kaltak",
    "gavat", "pezevenk", "gerizekali", "embesil", "dangalak", "beyinsiz", "namussuz",
    # English standalone profanity & slurs
    "fck", "fuk", "shit", "shite", "ass", "arse", "dick", "cock", "pussy", "crap", "stfu", "wtf",
    "kys", "hoe", "thot", "fag", "slut", "whore", "cunt", "twat", "prick", "wank",
    "idiot", "moron", "imbecile", "loser", "scum", "cuck", "nazi", "hitler", "rape",
    "rapist", "pedo", "porn", "nsfw", "boobs", "tits", "cum", "jizz", "dildo",
})

# Turkish Law 7258 illegal gambling, tipster solicitation & promo spam stems
GAMBLING_SUBS = (
    "bahis", "iddaa", "iddia", "kuponsat", "kuponver", "kuponal", "bankokupon", "garantikupon",
    "vipgrup", "vipkanal", "vipuyelik", "sikelimac", "sikevar", "kesintut", "garantimac",
    "denemebonus", "hosgeldinbonus", "freespin", "kayipbonus", "casino", "kazino", "rulet",
    "canlibahis", "kacakbahis", "slotoyun", "sweetbonanza", "aviator", "gatesofolympus",
    "1xbet", "betwon", "holiganbet", "sahabet", "meritking", "grandpasha", "matadorbet",
    "marsbahis", "jojobet", "bettilt", "mostbet", "melbet", "bets10", "mobilbahis",
    "rexbet", "bahigo", "superbahis", "betboo", "tempobet", "youwin", "tipobet", "piabet",
    "nesine", "bilyoner", "misli", "tuttur", "oley", "birebin",
    "betting", "bookmaker", "tipster", "fixedmatch", "telegramgrup", "whatsappgrup",
)

# Reserved usernames (anti-impersonation)
RESERVED_USERNAMES = frozenset({
    "admin", "administrator", "moderator", "mod", "ictus", "ictusfootball", "ictus_admin",
    "destek", "support", "resmi", "official", "sistem", "system", "root", "kurucu",
    "yonetici", "yetkili", "bot", "staff", "help", "info", "iletisim", "security", "kvkk",
})


def normalize_word(raw: str) -> str:
    """Fold Turkish, leetspeak, Cyrillic/Greek homoglyphs & invisible chars into clean ASCII letters."""
    s = _INVISIBLE_RE.sub("", str(raw or ""))
    s = unicodedata.normalize("NFKD", s).translate(_CHAR_FOLD).lower()
    s = _NON_ALPHA_RE.sub("", s)
    s = _REPEAT3_RE.sub(r"\1\1", s)
    return s


def _is_profane_token(tok: str) -> bool:
    if not tok or tok in SAFE_WORDS:
        return False
    tok1 = _REPEAT2_RE.sub(r"\1", tok)
    if tok1 in SAFE_WORDS:
        return False
    if tok in SOFT_EXACT_TOKENS or tok1 in SOFT_EXACT_TOKENS:
        return True
    if any(tok.startswith(p) or tok1.startswith(p) for p in HARD_PREFIXES):
        return True
    if any(sub in tok or sub in tok1 for sub in HARD_SUBSTRINGS):
        return True
    return False


def validate_username(raw: str) -> tuple[str | None, str]:
    """Validate & moderate a lobby @username (3-20 lowercase alphanumeric + underscore)."""
    u = str(raw or "").strip().lower()
    if not _USERNAME_RE.match(u):
        return None, "Kullanıcı adı 3-20 karakter olmalı ve yalnızca küçük harf, rakam veya alt çizgi (_) içermelidir."
    if u.startswith("_") or u.endswith("_") or "__" in u:
        return None, "Kullanıcı adı alt çizgi ile başlayıp bitemez veya çift alt çizgi içeremez."
    compact = normalize_word(u)
    parts = [normalize_word(p) for p in u.split("_") if p]
    if (
        u in RESERVED_USERNAMES
        or compact in RESERVED_USERNAMES
        or any(p in RESERVED_USERNAMES for p in parts)
        or "admin" in compact
        or "ictus" in compact
        or "moderat" in compact
    ):
        return None, "Bu kullanıcı adı sistem tarafından ayrılmıştır, lütfen farklı bir ad seçin."
    if _is_profane_token(compact) or any(_is_profane_token(p) for p in parts):
        return None, "Uygunsuz ifade içeren kullanıcı adı kullanılamaz."
    if any(sub in compact for sub in GAMBLING_SUBS):
        return None, "Bahis veya reklam çağrışımı içeren kullanıcı adı kullanılamaz."
    return u, ""


def moderate_message(raw: str) -> tuple[str | None, str]:
    """Run full zero-admin TR+EN profanity, evasion, 7258 gambling & spam filter (<1 ms)."""
    cleaned = _INVISIBLE_RE.sub("", str(raw or ""))
    txt = re.sub(r"\s+", " ", cleaned.strip())
    if len(txt) < 2:
        return None, "Mesaj en az 2 karakter olmalıdır."
    if len(txt) > 240:
        return None, "Mesaj en fazla 240 karakter olabilir."

    low_raw = txt.lower()
    low_folded = unicodedata.normalize("NFKD", txt).translate(_CHAR_FOLD).lower()

    # 1. Block URLs, social handles, DMs, phone numbers & IBANs (5651 & 7258 protection)
    if _URL_RE.search(low_raw) or _URL_RE.search(low_folded):
        return None, "Bağlantı, sosyal medya yönlendirmesi veya iletişim bilgisi paylaşmak yasaktır."
    if _CONTACT_RE.search(low_raw):
        return None, "Telefon numarası veya IBAN paylaşmak yasaktır."

    # 2. Block ALL-CAPS shouting spam
    letters = [ch for ch in txt if ch.isalpha()]
    if len(letters) >= 14:
        upper_ratio = sum(1 for ch in letters if ch.isupper()) / len(letters)
        if upper_ratio > 0.78:
            return None, "Lütfen tamamı büyük harften oluşan mesajlar göndermeyin."

    # 3. Tokenize & normalize
    raw_tokens = _TOKEN_RE.findall(txt)
    norm_tokens = [normalize_word(t) for t in raw_tokens]
    norm_tokens = [t for t in norm_tokens if t]

    # 4. 7258 gambling / tipster spam check (on both individual tokens & full collapsed text)
    collapsed_no_safe = "".join(t for t in norm_tokens if t not in SAFE_WORDS)
    if any(sub in collapsed_no_safe for sub in GAMBLING_SUBS):
        return None, "Bahis, kupon satışı veya promosyon içerikli mesajlara izin verilmez."

    # 5. Token-level hard & soft profanity/slur check
    for tok in norm_tokens:
        if _is_profane_token(tok):
            return None, "Mesajınız topluluk kurallarına aykırı ifade içerdiği için engellendi."

    # 6. Split-letter / spaced evasion detector (e.g. 'a m k', 's i k t i r', 'o c', 'f u c k')
    short_run: list[str] = []
    for tok in norm_tokens:
        if len(tok) <= 2:
            short_run.append(tok)
        else:
            if len(short_run) >= 2 and _is_profane_token("".join(short_run)):
                return None, "Mesajınız topluluk kurallarına aykırı ifade içerdiği için engellendi."
            short_run = []
    if len(short_run) >= 2 and _is_profane_token("".join(short_run)):
        return None, "Mesajınız topluluk kurallarına aykırı ifade içerdiği için engellendi."

    # 7. Adjacent 2-word fusion check (catches 'sik tir', 'am k', 'mother fucker', 'bull shit')
    for i in range(len(norm_tokens) - 1):
        a, b = norm_tokens[i], norm_tokens[i + 1]
        if a in SAFE_WORDS or b in SAFE_WORDS or len(a) > 6 or len(b) > 6:
            continue
        if _is_profane_token(a + b):
            return None, "Mesajınız topluluk kurallarına aykırı ifade içerdiği için engellendi."

    return txt, ""
