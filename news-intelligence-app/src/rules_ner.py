"""Rule-based NER baseline -- model family [1] for the NER task.

The specification asks for "simple regex rules for detecting capitalized
sequences, dates, and known patterns" to serve as "a very weak baseline for
comparison". That is exactly what this is: no training, no weights, no learned
parameters. It is deliberately simple so the comparison against the BiLSTM
tagger and the fine-tuned BERT tagger is meaningful.

Labels use the same inventory the spaCy-generated BIO tags use, so results line
up with the other two NER models: PERSON, ORG, GPE, NORP, DATE, TIME, MONEY,
PERCENT, QUANTITY, ORDINAL, CARDINAL.

Overlapping candidates are resolved by rule priority first, then by span length,
so "12 March 2024" wins over the bare year "2024".
"""

from __future__ import annotations

import re

# --------------------------------------------------------------------------- #
# Gazetteers -- small on purpose; this is a weak baseline
# --------------------------------------------------------------------------- #
COUNTRIES = {
    "Afghanistan", "Argentina", "Australia", "Austria", "Bangladesh", "Belgium",
    "Brazil", "Canada", "Chile", "China", "Colombia", "Denmark", "Egypt",
    "England", "Ethiopia", "Finland", "France", "Germany", "Greece", "India",
    "Indonesia", "Iran", "Iraq", "Ireland", "Israel", "Italy", "Japan", "Kenya",
    "Malaysia", "Mexico", "Morocco", "Nepal", "Netherlands", "Nigeria",
    "Norway", "Pakistan", "Peru", "Philippines", "Poland", "Portugal", "Qatar",
    "Russia", "Scotland", "Singapore", "Somalia", "Spain", "Sweden",
    "Switzerland", "Syria", "Taiwan", "Thailand", "Turkey", "Uganda",
    "Ukraine", "Venezuela", "Vietnam", "Wales", "Zimbabwe",
}

CITIES = {
    "Amsterdam", "Atlanta", "Bangalore", "Bangkok", "Barcelona", "Beijing",
    "Berlin", "Boston", "Brussels", "Cairo", "Chennai", "Chicago", "Dallas",
    "Delhi", "Denver", "Detroit", "Dubai", "Dublin", "Geneva", "Hollywood",
    "Houston", "Istanbul", "Jakarta", "Jerusalem", "Karachi", "Kolkata",
    "Lagos", "Lahore", "Lisbon", "London", "Madrid", "Manchester", "Manila",
    "Melbourne", "Miami", "Milan", "Moscow", "Mumbai", "Munich", "Nairobi",
    "Oslo", "Paris", "Philadelphia", "Phoenix", "Pittsburgh", "Rome",
    "Seattle", "Seoul", "Shanghai", "Singapore", "Sydney", "Tehran", "Tokyo",
    "Toronto", "Vancouver", "Vienna", "Warsaw", "Washington", "Zurich",
}

US_STATES = {
    "Alabama", "Alaska", "Arizona", "Arkansas", "California", "Colorado",
    "Connecticut", "Delaware", "Florida", "Georgia", "Hawaii", "Idaho",
    "Illinois", "Indiana", "Iowa", "Kansas", "Kentucky", "Louisiana", "Maine",
    "Maryland", "Massachusetts", "Michigan", "Minnesota", "Mississippi",
    "Missouri", "Montana", "Nebraska", "Nevada", "Ohio", "Oklahoma", "Oregon",
    "Pennsylvania", "Tennessee", "Texas", "Utah", "Vermont", "Virginia",
    "Washington", "Wisconsin", "Wyoming",
}

GPE_EXTRA = {"U.S.", "US", "USA", "U.K.", "UK", "EU", "UAE"}

GPE_TERMS = COUNTRIES | CITIES | US_STATES | GPE_EXTRA

NORP_TERMS = {
    "African", "American", "Arab", "Asian", "Australian", "Brazilian",
    "British", "Buddhist", "Canadian", "Catholic", "Chinese", "Christian",
    "Democrat", "Democratic", "Democrats", "Dutch", "Egyptian", "English",
    "European", "French", "German", "Greek", "Hindu", "Indian", "Iranian",
    "Iraqi", "Irish", "Islamic", "Israeli", "Italian", "Japanese", "Jewish",
    "Korean", "Latino", "Mexican", "Muslim", "Nigerian", "Pakistani",
    "Palestinian", "Republican", "Republicans", "Russian", "Scottish",
    "Spanish", "Swedish", "Swiss", "Syrian", "Turkish", "Ukrainian", "Welsh",
}

#: Head nouns that mark the end of an organisation name. Deliberately excludes
#: bare adjectives such as "Financial", "Technology", "Media" and "Energy":
#: those appear in ordinary prose and in job titles, so "Chief Financial
#: Officer" was being tagged as an organisation.
ORG_SUFFIX = (
    r"Inc|Corp|Corporation|Company|Co|Ltd|Limited|LLC|LLP|PLC|Group|Holdings|"
    r"Bank|University|College|School|Institute|Association|Agency|Ministry|"
    r"Department|Commission|Authority|Foundation|Partners|Capital|Ventures|"
    r"Technologies|Systems|Solutions|Networks|Motors|Airlines|Airways|"
    r"Pharmaceuticals|Laboratories|Labs|Studios|Industries|Securities|"
    r"Research|Advisors|Consulting|Analytics|Council|Committee|Federation|"
    r"League|Club|Union|Party|Exchange|Trust|Fund|Society"
)

#: Lowercase words allowed *inside* an organisation name.
#:
#: "and" is deliberately NOT here. Allowing it merged "General Motors and
#: Pemberton Research" into a single organisation, and inventing a company that
#: does not exist is worse for a KYC or monitoring alert than splitting one
#: agency into two. Official bodies whose names contain "and" are handled by
#: ``KNOWN_ORGS`` below, which runs at a higher priority.
ORG_CONNECTOR = r"of|for|&"

#: Multi-word organisations that the suffix rule cannot assemble on its own.
#: Matched verbatim at a higher priority than the generic pattern.
KNOWN_ORGS = {
    "Securities and Exchange Commission", "Federal Trade Commission",
    "Food and Drug Administration", "Department of Justice",
    "Department of Defense", "Federal Reserve", "European Commission",
    "European Union", "European Central Bank", "Bank of England",
    "Reserve Bank of India", "World Health Organization",
    "International Monetary Fund", "World Trade Organization", "World Bank",
    "United Nations", "Supreme Court", "Court of Appeals",
    "Environmental Protection Agency", "Competition and Markets Authority",
    "Financial Conduct Authority", "Serious Fraud Office",
}

#: Capitalised market and role words that precede an organisation in prose
#: ("Shares of Northwind Technologies Inc.") and must not be swallowed into the
#: name. Kept narrow on purpose -- "General" and "Global" stay allowed so that
#: "General Motors" and "Global Payments" still match.
ORG_RUN_SKIP = {
    "Shares", "Share", "Analysts", "Analyst", "Investors", "Investor",
    "Shareholders", "Shareholder", "Chief", "Officer", "Spokesman",
    "Spokeswoman", "Spokesperson", "Executives", "Executive",
}

PERSON_TITLE = (
    r"Mr|Mrs|Ms|Miss|Dr|Prof|Professor|President|Vice President|Senator|Sen|"
    r"Representative|Rep|Governor|Gov|Mayor|Judge|Justice|Chancellor|Minister|"
    r"Secretary|Ambassador|General|Colonel|Captain|Coach|Sir|Dame|Lord|Lady|"
    r"King|Queen|Prince|Princess|Pope|Rev|Reverend|Chairman|Chairwoman|CEO|CFO|CTO"
)

MONTHS = (
    r"January|February|March|April|May|June|July|August|September|October|"
    r"November|December|Jan|Feb|Mar|Apr|Jun|Jul|Aug|Sep|Sept|Oct|Nov|Dec"
)

WEEKDAYS = r"Monday|Tuesday|Wednesday|Thursday|Friday|Saturday|Sunday"

UNITS = (
    r"km|kilometres|kilometers|miles|mile|metres|meters|m|feet|ft|inches|"
    r"kg|kilograms|grams|g|tonnes|tons|pounds|lbs|acres|hectares|"
    r"litres|liters|gallons|degrees|percent"
)

#: Acronyms that are not organisations.
ACRONYM_STOP = {
    "A", "I", "AI", "AM", "PM", "CEO", "CFO", "CTO", "COO", "TV", "DNA", "GDP",
    "OK", "UK", "US", "USA", "EU", "UAE", "ID", "IT", "PC", "PR", "VS", "AD",
    "BC", "NO", "ON", "IN", "IS", "IT", "AN", "AS", "AT", "BE", "BY", "DO",
    "GO", "HE", "IF", "ME", "MY", "OF", "OR", "SO", "TO", "UP", "WE",
}

#: Job titles and role words. A capitalised run must not *start* with one of
#: these, otherwise "Chief Executive Maria Delgado" is captured as the person
#: "Chief Executive Maria" and the actual surname is dropped.
ROLE_WORDS = {
    "Financial", "Operating", "Senior", "Managing", "Acting", "Interim",
    "Former", "General", "Global", "Regional", "Technical", "Marketing",
    "Chief", "Executive", "Officer", "Vice", "Deputy", "Director", "Head",
    "Manager", "Founder", "Co-Founder", "Spokesman", "Spokeswoman",
    "Spokesperson", "Analyst", "Analysts", "Investor", "Investors",
    "Shareholder", "Shareholders", "Shares", "Share", "Chairman", "Chairwoman",
    "President", "Senator", "Governor", "Mayor", "Minister", "Secretary",
    "Ambassador", "Commissioner", "Coach", "Captain", "Judge", "Justice",
}

#: Words that disqualify a capitalised run from being a PERSON.
PERSON_STOP = set(
    (MONTHS + "|" + WEEKDAYS).split("|")
) | GPE_TERMS | NORP_TERMS | ROLE_WORDS | {
    "The", "This", "That", "These", "Those", "There", "Their", "They", "Then",
    "But", "And", "However", "Meanwhile", "Also", "After", "Before", "When",
    "While", "Since", "Because", "Although", "According", "Reuters",
    "Associated", "Press", "New", "News", "Monday", "Breaking", "Update",
    "Read", "Watch", "Photo", "Video", "Getty", "Images", "Source", "Credit",
}

NUMBER_WORDS = (
    r"one|two|three|four|five|six|seven|eight|nine|ten|eleven|twelve|twenty|"
    r"thirty|forty|fifty|sixty|seventy|eighty|ninety|hundred|thousand|million|"
    r"billion|trillion|dozens|hundreds|thousands|millions|billions"
)

ORDINAL_WORDS = (
    r"first|second|third|fourth|fifth|sixth|seventh|eighth|ninth|tenth|"
    r"eleventh|twelfth|twentieth|thirtieth|hundredth"
)

CAP_WORD = r"[A-Z][\w'’\-]*"


def _alt(terms) -> str:
    return "|".join(sorted((re.escape(t) for t in terms), key=len, reverse=True))


#: (priority, label, compiled pattern). Lower priority wins an overlap.
RULES: list[tuple[int, str, re.Pattern]] = [
    (
        1,
        "PERCENT",
        re.compile(r"\b\d+(?:\.\d+)?\s?(?:%|per\s?cent\b|percent\b)"),
    ),
    (
        1,
        "MONEY",
        re.compile(
            r"(?:(?:US)?\$|£|€|¥|₹|\bRs\.?\s?|\bINR\s|\bUSD\s|\bEUR\s|\bGBP\s)"
            r"\d[\d,]*(?:\.\d+)?(?:\s?(?:thousand|million|billion|trillion|crore|lakh))?"
            r"|\b\d[\d,]*(?:\.\d+)?\s?(?:million|billion|trillion|crore|lakh)?\s?"
            r"(?:dollars|euros|pounds|rupees|yen)\b"
        ),
    ),
    (
        2,
        "DATE",
        re.compile(
            rf"\b(?:{MONTHS})\.?\s+\d{{1,2}}(?:st|nd|rd|th)?(?:,\s*\d{{4}})?\b"
            rf"|\b\d{{1,2}}(?:st|nd|rd|th)?\s+(?:{MONTHS})\.?(?:,?\s*\d{{4}})?\b"
            rf"|\b(?:{MONTHS})\.?\s+\d{{4}}\b"
            r"|\b\d{1,2}[/-]\d{1,2}[/-]\d{2,4}\b"
            r"|\b\d{4}-\d{2}-\d{2}\b"
            rf"|\b(?:{WEEKDAYS})\b"
            r"|\b(?:yesterday|today|tomorrow|tonight)\b"
            r"|\b(?:last|next|this|past)\s+(?:week|month|year|quarter|decade|"
            rf"{WEEKDAYS})\b"
            r"|\b(?:19|20)\d{2}s?\b"
        ),
    ),
    (
        2,
        "TIME",
        re.compile(
            r"\b\d{1,2}(?::\d{2})?\s?(?:a\.?m\.?|p\.?m\.?)\b"
            r"|\b\d{1,2}:\d{2}(?::\d{2})?\b"
            r"|\b(?:this|late|early)\s+(?:morning|afternoon|evening)\b"
            r"|\b(?:midnight|noon)\b"
        ),
    ),
    (
        3,
        "QUANTITY",
        re.compile(rf"\b\d[\d,]*(?:\.\d+)?\s?(?:{UNITS})\b"),
    ),
    (
        3,
        "ORDINAL",
        re.compile(rf"\b\d+(?:st|nd|rd|th)\b|\b(?:{ORDINAL_WORDS})\b", re.IGNORECASE),
    ),
    (3, "ORG", re.compile(rf"\b(?:{_alt(KNOWN_ORGS)})\b")),
    (
        4,
        "ORG",
        re.compile(
            rf"\b(?!(?:{ORG_CONNECTOR}|{_alt(ORG_RUN_SKIP)})\s)"
            rf"(?:(?:{CAP_WORD}|{ORG_CONNECTOR})\s+){{0,5}}(?:{ORG_SUFFIX})\b\.?"
        ),
    ),
    (5, "ORG", re.compile(r"\b[A-Z]{2,6}\b")),
    (
        6,
        "PERSON",
        re.compile(rf"\b(?:{PERSON_TITLE})\.?\s+(?:{CAP_WORD}\s*){{1,3}}"),
    ),
    (7, "GPE", re.compile(rf"\b(?:{_alt(GPE_TERMS)})\b")),
    (7, "NORP", re.compile(rf"\b(?:{_alt(NORP_TERMS)})\b")),
    (
        # A capitalised run of 2-3 words, as long as it does not begin with a
        # role word, place, nationality, month or sentence connective. The
        # lookahead matters because ``finditer`` returns non-overlapping
        # matches: without it, a run starting at a role word swallows the real
        # name and the surname is never offered as a candidate.
        8,
        "PERSON",
        re.compile(
            rf"\b(?!(?:{_alt(PERSON_STOP)})\s)" rf"{CAP_WORD}(?:\s+{CAP_WORD}){{1,2}}\b"
        ),
    ),
    (
        9,
        "CARDINAL",
        re.compile(rf"\b\d[\d,]*(?:\.\d+)?\b|\b(?:{NUMBER_WORDS})\b", re.IGNORECASE),
    ),
]

ENTITY_TYPES = sorted({label for _, label, _ in RULES})


#: Abbreviations whose trailing dot belongs to the entity ("Acme Inc.").
ABBREV_END = re.compile(r"\b(?:Inc|Corp|Co|Ltd|Bros|Jr|Sr|St|Mt|Dept|Univ)\.$")


def _strip_terminal_period(text: str) -> str:
    """Drop a sentence-final period, but keep it on a real abbreviation.

    The ORG pattern ends in an optional dot so that "Acme Inc." is captured
    whole; without this, an organisation at the end of a sentence swallows the
    full stop as well.
    """
    if text.endswith(".") and not ABBREV_END.search(text):
        return text[:-1]
    return text


def _valid(label: str, text: str) -> bool:
    """Reject candidates that the cheap patterns get obviously wrong."""
    stripped = text.strip()
    if not stripped:
        return False
    if label == "ORG" and stripped.isupper() and stripped in ACRONYM_STOP:
        return False
    if label == "PERSON":
        words = [w for w in re.split(r"\s+", stripped) if w]
        if any(w.strip(".,") in PERSON_STOP for w in words):
            return False
        if len(words) < 2:
            return False
    return True


def extract(text: str) -> list[dict]:
    """Return non-overlapping entity spans as dicts with start, end, text, label."""
    if not isinstance(text, str) or not text.strip():
        return []

    candidates = []
    for priority, label, pattern in RULES:
        for match in pattern.finditer(text):
            trimmed = _strip_terminal_period(match.group(0).rstrip())
            end = match.start() + len(trimmed)
            if not _valid(label, trimmed):
                continue
            candidates.append(
                {
                    "start": match.start(),
                    "end": end,
                    "text": trimmed,
                    "label": label,
                    "_priority": priority,
                }
            )

    # Priority first, then longest span, then leftmost.
    candidates.sort(key=lambda c: (c["_priority"], -(c["end"] - c["start"]), c["start"]))

    accepted: list[dict] = []
    for cand in candidates:
        if any(cand["start"] < a["end"] and a["start"] < cand["end"] for a in accepted):
            continue
        accepted.append(cand)

    accepted.sort(key=lambda c: c["start"])
    for cand in accepted:
        cand.pop("_priority", None)
    return accepted


def to_bio(tokens: list[str], spans: list[dict], offsets: list[tuple[int, int]]) -> list[str]:
    """Convert character spans to token-level BIO tags.

    Provided so this baseline can be scored with ``seqeval`` against the same
    BIO files the other two NER models were trained on.
    """
    tags = ["O"] * len(tokens)
    for span in spans:
        first = True
        for idx, (start, end) in enumerate(offsets):
            if start >= span["end"] or end <= span["start"]:
                continue
            tags[idx] = ("B-" if first else "I-") + span["label"]
            first = False
    return tags
