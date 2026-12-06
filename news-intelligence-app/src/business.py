"""Business use-case lens.

The three NLP tasks produce a category, a set of entities and a summary. On
their own those are technical outputs. The six business use cases in the project
specification each need a different *reading* of the same outputs, so this
module turns them into a business signal: a label, a severity, the entities that
matter for that audience, and a recommended action.

Nothing here is a model. It is deterministic post-processing over the model
outputs, which is what makes the app useful to the audiences the specification
names -- enterprise monitoring, brand risk, KYC, e-learning, compliance and
sales -- rather than only to a data scientist.
"""

from __future__ import annotations

import re

SEVERITY_ORDER = {"critical": 3, "elevated": 2, "routine": 1, "informational": 0}

SEVERITY_COLOUR = {
    "critical": "#b3261e",
    "elevated": "#b06000",
    "routine": "#1b5e20",
    "informational": "#37474f",
}


def _signal(label, severity, keywords, action):
    return {
        "label": label,
        "severity": severity,
        "keywords": keywords,
        "action": action,
    }


USE_CASES: dict[str, dict] = {
    "Enterprise News Monitoring": {
        "description": (
            "Classify articles into business-relevant buckets, pull out companies, "
            "products and places, and summarize for an executive dashboard."
        ),
        "focus_entities": ["ORG", "PRODUCT", "GPE", "MONEY", "PERCENT", "DATE"],
        "signals": [
            _signal(
                "Regulation",
                "elevated",
                ["regulat*", "compliance", "antitrust", "investigation", "probe",
                 "ruling", "legislation", "policy", "sanction*", "fine", "penalty"],
                "Route to the legal and compliance channel.",
            ),
            _signal(
                "Competitor move",
                "elevated",
                ["launch", "unveil", "acquire", "acquisition", "merger", "partnership",
                 "expands", "expansion", "market share", "rival", "competitor"],
                "Add to the weekly competitive brief.",
            ),
            _signal(
                "Market trend",
                "routine",
                ["growth", "demand", "forecast", "outlook", "revenue", "earnings",
                 "shares", "index", "inflation", "quarterly"],
                "Feed into the market-trends dashboard.",
            ),
        ],
        "default": _signal(
            "General business news", "informational", [], "No action required."
        ),
    },
    "Brand & Reputation Risk": {
        "description": (
            "Scan for mentions of the organisation, its brands and its people, "
            "classify the tone of the coverage, and summarize for a fast PR response."
        ),
        "focus_entities": ["ORG", "PERSON", "PRODUCT", "GPE", "DATE"],
        "signals": [
            _signal(
                "Crisis",
                "critical",
                ["lawsuit", "sued", "scandal", "recall", "boycott", "outage",
                 "breach", "hack", "leak", "fraud", "allegation", "accused",
                 "apolog*", "backlash", "controversy", "resign*", "fired",
                 "investigation", "death", "injury", "fatal"],
                "Escalate to PR leadership now; draft a holding statement.",
            ),
            _signal(
                "Negative sentiment",
                "elevated",
                ["criticis*", "complaint", "concern", "disappoint*", "decline",
                 "fell", "loss", "cut", "delay", "problem", "fault", "warning",
                 "antitrust", "probe", "scrutiny"],
                "Monitor closely; prepare talking points.",
            ),
            _signal(
                "Positive PR",
                "routine",
                ["award", "wins", "winner", "celebrat*", "praise", "record",
                 "milestone", "charity", "donate", "launch", "honour", "honor"],
                "Amplify on owned social channels.",
            ),
        ],
        "default": _signal(
            "Neutral mention", "informational", [], "Log the mention; no response needed."
        ),
    },
    "Financial Due Diligence & KYC": {
        "description": (
            "Separate general news from legal issues, sanctions and financial "
            "performance, and extract the persons, organisations and places an "
            "analyst must check during onboarding or investment review."
        ),
        "focus_entities": ["ORG", "PERSON", "GPE", "MONEY", "DATE", "LAW", "NORP"],
        "signals": [
            _signal(
                "Sanctions / financial crime",
                "critical",
                ["sanction*", "money launder", "terroris*", "embargo", "blacklist",
                 "watchlist", "ofac", "bribery", "corrupt*", "fraud", "embezzl*",
                 "insider trading", "ponzi", "tax evasion"],
                "Hard stop: flag for enhanced due diligence before onboarding.",
            ),
            _signal(
                "Legal proceedings",
                "elevated",
                ["indict*", "charged", "convict*", "lawsuit", "litigation", "court",
                 "trial", "settlement", "subpoena", "guilty", "plea", "arrest",
                 "regulatory action", "cease and desist", "antitrust",
                 "investigation", "probe"],
                "Attach to the KYC file and request legal review.",
            ),
            _signal(
                "Financial performance",
                "routine",
                ["earnings", "revenue", "profit", "loss", "quarterly", "guidance",
                 "debt", "bankrupt*", "insolven*", "downgrade", "upgrade", "rating",
                 "ipo", "funding", "valuation"],
                "Include in the financial health summary.",
            ),
        ],
        "default": _signal(
            "General news", "informational", [], "No adverse media detected."
        ),
    },
    "E-Learning Content Intelligence": {
        "description": (
            "Classify reference material into learning domains, extract the "
            "technologies and standards mentioned to build a keyword index, and "
            "summarize long readings into quick overviews."
        ),
        "focus_entities": ["ORG", "PRODUCT", "WORK_OF_ART", "LAW", "PERSON"],
        "signals": [
            _signal(
                "AI & Data",
                "routine",
                ["artificial intelligence", "machine learning", "deep learning",
                 "neural", "llm", "model", "dataset", "algorithm", "nlp",
                 "computer vision", "analytics", "data science"],
                "Index under the AI & Data learning path.",
            ),
            _signal(
                "Cloud & Infrastructure",
                "routine",
                ["cloud", "aws", "azure", "kubernetes", "docker", "serverless*",
                 "devops", "infrastructure", "microservice*", "database", "api"],
                "Index under the Cloud learning path.",
            ),
            _signal(
                "Cybersecurity",
                "elevated",
                ["security", "vulnerab*", "exploit", "malware", "ransomware",
                 "phishing*", "encryption*", "zero-day", "breach", "firewall",
                 "authentication", "compliance"],
                "Index under the Cybersecurity learning path.",
            ),
        ],
        "default": _signal(
            "General reading", "informational", [], "Add to the general library."
        ),
    },
    "Regulatory & Policy Tracking": {
        "description": (
            "Identify news about laws, regulations and policy changes, extract the "
            "regulatory bodies, affected industries and effective dates, and "
            "summarize so compliance officers can prioritise."
        ),
        "focus_entities": ["LAW", "ORG", "GPE", "DATE", "NORP", "MONEY"],
        "signals": [
            _signal(
                "New obligation",
                "critical",
                ["must comply", "takes effect", "effective from", "deadline",
                 "mandatory", "requirement", "enacted", "passed into law",
                 "new rule", "new regulation", "directive", "statute"],
                "Open a compliance task with the stated deadline.",
            ),
            _signal(
                "Enforcement action",
                "elevated",
                ["fine", "penalty", "enforcement", "violation", "breach of",
                 "sanction*", "censure", "audit", "investigation", "ruling"],
                "Review internal controls against the cited violation.",
            ),
            _signal(
                "Policy consultation",
                "routine",
                ["propose*", "draft", "consultation", "comment period", "review",
                 "bill", "amendment", "white paper", "guidance"],
                "Track; submit a response if in scope.",
            ),
        ],
        "default": _signal(
            "No regulatory content", "informational", [], "Not compliance-relevant."
        ),
    },
    "Sales & CRM Customer Intelligence": {
        "description": (
            "Monitor news about customers and prospects, classify it into "
            "opportunity or risk, extract the company and industry entities, and "
            "summarize so sales can tailor outreach."
        ),
        "focus_entities": ["ORG", "PERSON", "MONEY", "GPE", "DATE", "PRODUCT"],
        "signals": [
            _signal(
                "Expansion / opportunity",
                "elevated",
                ["expand*", "expansion", "new office", "hiring", "hires", "funding",
                 "raised", "series a", "series b", "ipo", "growth", "new market",
                 "invest", "contract win", "awarded"],
                "Trigger an outreach play; reference the event.",
            ),
            _signal(
                "Mergers & acquisitions",
                "elevated",
                ["acquire", "acquisition", "merger", "merge", "takeover",
                 "buyout", "divest*", "spin-off", "stake"],
                "Re-map the account; decision makers may change.",
            ),
            _signal(
                "Risk / churn signal",
                "critical",
                ["layoff", "job cuts", "redundanc*", "restructur*", "bankrupt*",
                 "insolven*", "shut down", "closure", "downsiz*", "loss",
                 "profit warning", "ceo steps down", "resign*"],
                "Flag to the account owner; renewal risk.",
            ),
        ],
        "default": _signal(
            "No commercial signal", "informational", [], "No sales action."
        ),
    },
}

USE_CASE_NAMES = list(USE_CASES)


#: Cues that flip the meaning of a nearby keyword, e.g. "would not lead to
#: layoffs". Checked in the 40 characters before a hit. This is a blunt guard,
#: not a parser -- it will occasionally suppress a genuine signal, which is the
#: right trade-off for an alerting layer that must not cry wolf.
NEGATION = re.compile(
    r"\b(?:not|no|never|without|denies|denied|deny|denying|avoid|avoided|"
    r"avoids|rules out|ruled out|ruling out|won't|will not|would not|"
    r"didn't|did not|doesn't|does not|unlikely|dismissed)\b"
)

NEGATION_WINDOW = 40


#: Suffixes a whole-word keyword is allowed to pick up, so "loss" also matches
#: "losses". Deliberately excludes "-ion": it would make "bill" match "billion".
#: Keywords that genuinely need that, such as "regulat*", are marked as stems.
INFLECTIONS = r"(?:s|es|ed|d|ing|ings)?"


def _pattern(keyword: str) -> str:
    """Regex for one keyword.

    * ``"regulat*"``  -- trailing star means stem: matches regulation, regulatory
    * ``"money launder"`` or ``"zero-day"`` -- phrases match as substrings
    * ``"loss"``      -- whole word plus simple inflections
    """
    if keyword.endswith("*"):
        return rf"\b{re.escape(keyword[:-1])}"
    if " " in keyword or not keyword.isalpha():
        return re.escape(keyword)
    return rf"\b{re.escape(keyword)}{INFLECTIONS}\b"


def _matches(text_lower: str, keywords) -> list[str]:
    """Keywords present in the text, skipping ones inside a negation."""
    hits = []
    for kw in keywords:
        for match in re.finditer(_pattern(kw), text_lower):
            window = text_lower[max(0, match.start() - NEGATION_WINDOW) : match.start()]
            if NEGATION.search(window):
                continue
            # Report the text that actually matched, not the pattern, so the UI
            # shows the reader a word from their own article.
            hits.append(match.group(0).strip())
            break
    return hits


def analyse(
    use_case: str,
    text: str,
    category: str | None = None,
    confidence: float | None = None,
    entities: list[dict] | None = None,
    summary: str | None = None,
) -> dict:
    """Turn model outputs into a business signal for one use case."""
    config = USE_CASES[use_case]
    haystack = " ".join(part for part in (text or "", summary or "") if part).lower()
    entities = entities or []

    best = None
    all_hits: list[str] = []
    for signal in config["signals"]:
        hits = _matches(haystack, signal["keywords"])
        if not hits:
            continue
        all_hits.extend(hits)
        if best is None or SEVERITY_ORDER[signal["severity"]] > SEVERITY_ORDER[
            best["severity"]
        ]:
            best = {**signal, "hits": hits}

    if best is None:
        best = {**config["default"], "hits": []}

    priority = config["focus_entities"]
    ranked = sorted(
        entities,
        key=lambda e: (
            priority.index(e["label"]) if e["label"] in priority else len(priority),
            e["start"],
        ),
    )

    seen: set[tuple[str, str]] = set()
    key_entities = []
    for ent in ranked:
        marker = (ent["label"], ent["text"].lower())
        if marker in seen:
            continue
        seen.add(marker)
        key_entities.append(ent)
        if len(key_entities) >= 12:
            break

    return {
        "use_case": use_case,
        "description": config["description"],
        "business_label": best["label"],
        "severity": best["severity"],
        "severity_colour": SEVERITY_COLOUR[best["severity"]],
        "matched_signals": sorted(set(best["hits"]))[:10],
        "all_matched": sorted(set(all_hits))[:20],
        "recommendation": best["action"],
        "key_entities": key_entities,
        "focus_entities": priority,
        "category": category,
        "category_confidence": confidence,
    }


def briefing_line(result: dict) -> str:
    """One-line headline for the alert feed."""
    bits = [f"[{result['severity'].upper()}]", result["business_label"]]
    if result.get("category"):
        bits.append(f"- category: {result['category']}")
    orgs = [e["text"] for e in result["key_entities"] if e["label"] == "ORG"][:3]
    if orgs:
        bits.append("- " + ", ".join(orgs))
    return " ".join(bits)
