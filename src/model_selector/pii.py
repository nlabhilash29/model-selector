"""Heuristic PII and secret scrubbing. Optional Presidio hook if installed.

Patterns are linear (no nested unbounded quantifiers) so a hostile log line
cannot stall the process. Input longer than MAX_SCRUB_CHARS is clipped first.
"""

from __future__ import annotations

import os
import re
from typing import Any, Callable

from model_selector.limits import MAX_SCRUB_CHARS, clip

EMAIL_RE = re.compile(r"\b[A-Za-z0-9._%+-]{1,64}@[A-Za-z0-9.-]{1,253}\.[A-Za-z]{2,24}\b")
# US-style groups, Indian 10-digit mobiles, and E.164.
PHONE_RE = re.compile(
    r"(?<!\w)(?<!\d\.)(?!0\.\d)(?:"
    r"\+91[\s.-]?[6-9]\d{9}|"
    r"[6-9]\d{9}|"
    r"\+\d{1,3}[\s.-]?\d{6,12}|"
    r"(?:\+?\d{1,3}[\s.-]?)?(?:\(?\d{3}\)?[\s.-]?)\d{3}[\s.-]?\d{4}"
    r")(?!\w)"
)
# Two capitalised tokens. The second token must not continue into a hyphenated
# product term such as Wi-Fi, so "Laptop Wi-Fi" is left intact.
NAME_RE = re.compile(r"\b([A-Z][a-z]{1,20})\s+([A-Z][a-z]{1,20})(?![-A-Za-z0-9])")
_NEXT_NAME_RE = re.compile(r"[ \t]+([A-Z][a-z]{1,20})(?![-A-Za-z0-9])")
SSN_RE = re.compile(r"\b\d{3}-\d{2}-\d{4}\b")
AADHAAR_RE = re.compile(r"\b\d{4}[\s-]?\d{4}[\s-]?\d{4}\b")
PAN_RE = re.compile(r"\b[A-Z]{5}[0-9]{4}[A-Z]\b")
IBAN_RE = re.compile(r"\b[A-Z]{2}\d{2}[A-Z0-9]{11,30}\b")
JWT_RE = re.compile(r"\beyJ[A-Za-z0-9_-]{8,}\.[A-Za-z0-9_-]{8,}\.[A-Za-z0-9_-]{8,}\b")
SECRET_RE = re.compile(
    r"\b(?:sk-|rk-|sk-ant-|sk-or-|xai-|ghp_|gho_|github_pat_|xox[baprs]-|AKIA|ASIA)[A-Za-z0-9_\-]{8,}\b"
)
BEARER_RE = re.compile(r"(?i)\b(bearer\s+)[A-Za-z0-9._\-+/=]{8,}")
IP_RE = re.compile(r"\b(?:\d{1,3}\.){3}\d{1,3}\b")
IPV6_RE = re.compile(r"\b(?:[A-Fa-f0-9]{1,4}:){2,7}[A-Fa-f0-9]{1,4}\b")
CARD_CANDIDATE_RE = re.compile(r"\b(?:\d[ -]?){13,19}\b")

_NAME_FIELDS = {
    "full_name",
    "fullname",
    "first_name",
    "last_name",
    "given_name",
    "family_name",
    "customer_name",
    "user_name",
    "employee_name",
    "person",
    "contact_name",
    "person_name",
}
_ADDRESS_FIELDS = {
    "address",
    "street",
    "street_address",
    "addr",
    "address1",
    "address2",
    "city",
    "postal_code",
    "zip",
    "pincode",
    "pin_code",
}

_SKIP_FIRST = {
    "Service", "Request", "Incident", "Problem", "Change", "Admin", "Access",
    "Policy", "Handover", "Root", "Cause",
    "Work", "Learning", "Loop", "Open", "Router", "Model", "Selector",
    "The", "This", "That", "A", "An",
}
# Common tech nouns and product words. A pair is kept when either token is listed.
_TECH_NOUNS = {
    "Wifi", "WiFi", "Wi", "Fi", "Laptop", "Mac", "Office", "Windows", "Linux",
    "Android", "Iphone", "Ipad", "Chrome", "Firefox", "Safari", "Edge",
    "Vpn", "Dns", "Dhcp", "Usb", "Ssid", "Lan", "Wan", "Cpu", "Gpu", "Ram",
    "Ssd", "Hdd", "Api", "Sdk", "Json", "Yaml", "Http", "Https", "Tcp",
    "Bluetooth", "Ethernet", "Outlook", "Excel", "Word", "Github", "Gitlab",
    "Docker", "Kubernetes", "Python", "Java", "Linux", "Ubuntu", "Debian",
    "Printer", "Monitor", "Keyboard", "Mouse", "Headset", "Webcam",
    "Network", "Wireless", "Driver", "Router", "Modem", "Firewall",
    "Email", "Inbox", "Calendar", "Password", "Account", "Ticket",
}
# Words from headings, instructions and product names. None is used as a person's name, and
# removing them put "[NAME]" into answers and test inputs, which changed how they scored.
_ORDINARY_WORDS = set(
    """Access Account Action Actions Active Additional Adobe Analytics Answer Approval Assigned Background
    Behavior Business Center Check Checkout Cloud Code Current Customer Data Database Date Deploy
    Description Details Diagnosis Directory Drive Error Escalation Expected Factual Findings Fix Follow
    Google Handover Hi Hire Human Impact Information Input Issue Items Latency Likely Manager
    Microsoft Name New Next Note Notes Onboarding Output Overview Owner Payment Pending Photoshop Please
    Portal Possible Priority Problem Recommendation Recommended Reset Resolution Response Result Review
    Server Signals Slack Status Step Steps Studio Suggested Summary System Taken Technical Ticket
    Time Timeline Token Update User Version Workspace""".split()
)
# Ordinary at the start of a heading ("Key Points", "Short Answer"), but also real surnames.
_HEADING_STARTS = {"Key", "Short"}
_NAME_ALLOWLIST = {
    "Wi-Fi", "WiFi", "Mac Wi-Fi", "Laptop Wi-Fi", "Office Wi-Fi",
    "Service Request", "Root Cause", "Open Router", "Model Selector",
}
_SKIP_TOKEN = _SKIP_FIRST | _TECH_NOUNS | {
    "Licence", "License", "Admin", "Group",
    "Design", "Operations", "Team", "Department", "Support", "Engineering",
    "Finance", "Sales", "Marketing", "Security", "Platform", "Product",
    "Customer", "Success", "People", "Legal", "Office",
}
_CATALOG_TERMS: set[str] = set()
_DOMAIN_VALUES: set[str] = set()


def reset_catalog_terms() -> None:
    """Drop user-supplied allowlist terms. Tests use this so one sample cannot leak into the next."""
    _CATALOG_TERMS.clear()
    _DOMAIN_VALUES.clear()
    _NAME_ALLOWLIST.intersection_update({
        "Wi-Fi", "WiFi", "Mac Wi-Fi", "Laptop Wi-Fi", "Office Wi-Fi",
        "Service Request", "Root Cause", "Open Router", "Model Selector",
    })


def allow_catalog_terms(terms: list[str] | set[str] | tuple[str, ...]) -> None:
    """Keep user-supplied catalog and domain phrases out of the [NAME] redaction."""
    for term in terms:
        text = str(term or "").strip()
        if not text:
            continue
        _CATALOG_TERMS.add(text)
        _NAME_ALLOWLIST.add(text)
        _DOMAIN_VALUES.add(text.lower())

_EXTRA_DETECTOR: Callable[[str], str] | None = None


def set_detector(fn: Callable[[str], str] | None) -> None:
    """Install a stronger detector. Used by the optional Presidio extra."""
    global _EXTRA_DETECTOR
    _EXTRA_DETECTOR = fn


def _maybe_load_presidio() -> None:
    if os.environ.get("MODEL_SELECTOR_PRESIDIO", "").strip() not in {"1", "true", "yes"}:
        return
    if _EXTRA_DETECTOR is not None:
        return
    try:
        from presidio_analyzer import AnalyzerEngine
        from presidio_anonymizer import AnonymizerEngine
    except Exception:
        return
    analyzer = AnalyzerEngine()
    anonymizer = AnonymizerEngine()

    def _run(text: str) -> str:
        results = analyzer.analyze(text=text, language="en")
        return anonymizer.anonymize(text=text, analyzer_results=results).text

    set_detector(_run)


def luhn_ok(digits: str) -> bool:
    if not digits.isdigit() or not 13 <= len(digits) <= 19:
        return False
    total = 0
    reverse = digits[::-1]
    for i, ch in enumerate(reverse):
        n = ord(ch) - 48
        if i % 2 == 1:
            n *= 2
            if n > 9:
                n -= 9
        total += n
    return total % 10 == 0


def _verhoeff_ok(digits: str) -> bool:
    if not digits.isdigit() or len(digits) != 12:
        return False
    d = (
        (0, 1, 2, 3, 4, 5, 6, 7, 8, 9),
        (1, 2, 3, 4, 0, 6, 7, 8, 9, 5),
        (2, 3, 4, 0, 1, 7, 8, 9, 5, 6),
        (3, 4, 0, 1, 2, 8, 9, 5, 6, 7),
        (4, 0, 1, 2, 3, 9, 5, 6, 7, 8),
        (5, 9, 8, 7, 6, 0, 4, 3, 2, 1),
        (6, 5, 9, 8, 7, 1, 0, 4, 3, 2),
        (7, 6, 5, 9, 8, 2, 1, 0, 4, 3),
        (8, 7, 6, 5, 9, 3, 2, 1, 0, 4),
        (9, 8, 7, 6, 5, 4, 3, 2, 1, 0),
    )
    p = (
        (0, 1, 2, 3, 4, 5, 6, 7, 8, 9),
        (1, 5, 7, 6, 2, 8, 3, 0, 9, 4),
        (5, 8, 0, 3, 7, 9, 6, 1, 4, 2),
        (8, 9, 1, 6, 0, 4, 3, 5, 2, 7),
        (9, 4, 5, 3, 1, 2, 6, 8, 7, 0),
        (4, 2, 8, 6, 5, 7, 3, 9, 0, 1),
        (2, 7, 9, 3, 8, 0, 6, 4, 1, 5),
        (7, 0, 4, 6, 9, 1, 3, 2, 5, 8),
    )
    c = 0
    for i, ch in enumerate(reversed(digits)):
        c = d[c][p[i % 8][ord(ch) - 48]]
    return c == 0


def _iban_ok(value: str) -> bool:
    compact = re.sub(r"\s+", "", value).upper()
    if not 15 <= len(compact) <= 34:
        return False
    rearranged = compact[4:] + compact[:4]
    numeric = ""
    for ch in rearranged:
        if ch.isdigit():
            numeric += ch
        elif "A" <= ch <= "Z":
            numeric += str(ord(ch) - 55)
        else:
            return False
    try:
        return int(numeric) % 97 == 1
    except ValueError:
        return False


def _redact_cards(text: str) -> str:
    def repl(match: re.Match[str]) -> str:
        digits = re.sub(r"\D", "", match.group(0))
        if luhn_ok(digits):
            return "[CARD]"
        return match.group(0)

    return CARD_CANDIDATE_RE.sub(repl, text)


def _redact_aadhaar(text: str) -> str:
    def repl(match: re.Match[str]) -> str:
        digits = re.sub(r"\D", "", match.group(0))
        # Redact 12-digit Aadhaar-like values. Prefer checksum hits, but still
        # redact grouped 4-4-4 forms that look like an Aadhaar printout.
        grouped = bool(re.search(r"\d{4}[\s-]\d{4}[\s-]\d{4}", match.group(0)))
        if _verhoeff_ok(digits) or grouped:
            return "[AADHAAR]"
        return match.group(0)

    return AADHAAR_RE.sub(repl, text)


def _redact_iban(text: str) -> str:
    def repl(match: re.Match[str]) -> str:
        return "[IBAN]" if _iban_ok(match.group(0)) else match.group(0)

    return IBAN_RE.sub(repl, text)


def _protect_allowlisted(text: str, redact) -> str:
    """Scrub the gaps between user-allowlisted phrases, and leave those phrases intact."""
    phrases = sorted({term for term in _CATALOG_TERMS | _NAME_ALLOWLIST if term}, key=len, reverse=True)
    if not phrases:
        return redact(text)
    pattern = re.compile("|".join(re.escape(term) for term in phrases))
    parts = []
    last = 0
    for match in pattern.finditer(text):
        parts.append(redact(text[last:match.start()]))
        parts.append(match.group(0))
        last = match.end()
    parts.append(redact(text[last:]))
    return "".join(parts)


def _name_spans(text: str) -> list[tuple[int, int]]:
    """Where person names are: a capitalised pair, plus any surname right after it.

    An ordinary word before a name ("Hi Priya Sharma") is stepped over, not paired with it.
    """
    spans = []
    position = 0
    while match := NAME_RE.search(text, position):
        first, last = match.groups()
        pair = f"{first} {last}"
        if pair in _NAME_ALLOWLIST or pair in _CATALOG_TERMS or pair.lower() in _DOMAIN_VALUES:
            position = match.end()
        elif first in _SKIP_TOKEN or first in _ORDINARY_WORDS or first in _HEADING_STARTS:
            position = match.start(2)
        elif last in _HEADING_STARTS and "\n" in match.group(0):
            position = match.start(2)  # The next heading, not a surname.
        elif last in _SKIP_TOKEN or last in _ORDINARY_WORDS:
            position = match.end()
        else:
            end = match.end()
            while (extra := _NEXT_NAME_RE.match(text, end)) and not (
                extra.group(1) in _SKIP_TOKEN or extra.group(1) in _ORDINARY_WORDS
            ):
                end = extra.end()
            spans.append((match.start(), end))
            position = end
    return spans


def _hide_names(text: str) -> str:
    pieces = []
    done = 0
    for start, end in _name_spans(text):
        pieces += [text[done:start], "[NAME]"]
        done = end
    return "".join([*pieces, text[done:]])


def scrub_text(text: str, *, hide_names: bool = True) -> str:
    if not text:
        return text
    text = clip(str(text), MAX_SCRUB_CHARS)
    _maybe_load_presidio()
    text = EMAIL_RE.sub("[EMAIL]", text)
    text = JWT_RE.sub("[JWT]", text)
    text = SECRET_RE.sub("[SECRET]", text)
    text = BEARER_RE.sub(r"\1[SECRET]", text)
    text = SSN_RE.sub("[SSN]", text)
    text = PAN_RE.sub("[PAN]", text)
    text = _redact_iban(text)
    text = _redact_cards(text)
    text = _redact_aadhaar(text)
    text = PHONE_RE.sub("[PHONE]", text)
    text = IP_RE.sub("[IP]", text)
    text = IPV6_RE.sub("[IP]", text)

    if not hide_names:
        return text
    text = _protect_allowlisted(text, _hide_names)
    if _EXTRA_DETECTOR is not None:
        try:
            text = _EXTRA_DETECTOR(text)
        except Exception:  # nosec B110
            pass
    return text


def _person_names(value: Any) -> list[str]:
    found: list[str] = []
    if isinstance(value, str):
        for start, end in _name_spans(value):
            name = value[start:end]
            if scrub_text(name) != name:
                found.append(name)
    elif isinstance(value, list):
        for item in value:
            found.extend(_person_names(item))
    elif isinstance(value, dict):
        for key, item in value.items():
            if str(key).lower() in _NAME_FIELDS and isinstance(item, str) and item.strip():
                if scrub(item) != item:
                    found.append(item.strip())
            else:
                found.extend(_person_names(item))
    return found


_FAKE_NAMES = ("Alex Rivera", "Jordan Hale", "Casey Nguyen", "Riley Chen", "Morgan Patel", "Quinn Adler")


_PERSON = r"([A-Z][a-z]{1,20}[ \t]+[A-Z][a-z]{1,20})(?![-A-Za-z0-9])"
# A written case is invented text full of product names ("Active Directory", "Google Analytics"),
# so a name is replaced only where the wording shows it is a person.
_PERSON_CUES = (
    re.compile(
        r"(?:\bI'm|\bI am|\b[Mm]y name is|\b[Tt]his is|\b[Uu]ser:|\b[Rr]equester:|\b[Ee]mployee:|\b[Pp]erson:)[ \t]+" + _PERSON
    ),
    re.compile(
        _PERSON + r",[ \t]+(?:an?[ \t]+|the[ \t]+)?(?:[A-Z][a-z]+[ \t]+){0,3}"
        r"(?:Manager|Engineer|Lead|Analyst|Director|Designer|Developer|Intern|Contractor|Specialist|Coordinator)\b"
    ),
    re.compile(_PERSON + r"[ \t]+(?:needs|wants|requests|requested|asks|asked|reports|reported|is requesting|has requested|holds)\b"),
)
_NOT_A_PERSON = {"Directory", "Analytics", "Workspace", "Cloud", "Drive", "Studio", "Teams", "Center", "Desktop", "Portal", "Server", "Password", "Account"}


def _written_person_names(value: Any) -> list[str]:
    found: list[str] = []
    if isinstance(value, str):
        for cue in _PERSON_CUES:
            for match in cue.finditer(value):
                name = match.group(1)
                if name.split()[-1] not in _NOT_A_PERSON and scrub_text(name) != name:
                    found.append(name)
    elif isinstance(value, list):
        for item in value:
            found.extend(_written_person_names(item))
    elif isinstance(value, dict):
        for key, item in value.items():
            if str(key).lower() in _NAME_FIELDS and isinstance(item, str) and item.strip():
                if scrub(item) != item:
                    found.append(item.strip())
            else:
                found.extend(_written_person_names(item))
    return found


_NAME_PLACEHOLDER = re.compile(r"\[(?:FULL[ _])?(?:NAME|PERSON|PERSON[ _]NAME|USER[ _]NAME|EMPLOYEE[ _]NAME)\]", re.I)


def fakify_written_case(case_input: Any, expected: Any, *, invented: bool = False) -> tuple[Any, Any]:
    """Replace person names in a written case with fake names. Do not use [NAME]."""
    mapping: dict[str, str] = {}
    # Only text a model made up is read narrowly. Your own text may hold real names.
    find = _written_person_names if invented else _person_names
    for name in find(case_input) + find(expected):
        key = " ".join(name.split()).lower()
        if key not in mapping:
            # Given out in order of appearance, so doing this twice changes nothing.
            mapping[key] = _FAKE_NAMES[len(mapping) % len(_FAKE_NAMES)]
    names = re.compile("|".join(r"\s+".join(map(re.escape, name.split())) for name in sorted(mapping, key=len, reverse=True)), re.I) if mapping else None

    # A model that was shown "[NAME]" writes it too. One case then had a placeholder where the next had a name.
    taken = f"{case_input} {expected}".lower()
    spare = next((name for name in _FAKE_NAMES if name not in mapping.values() and name.lower() not in taken), _FAKE_NAMES[-1])

    def _walk(value: Any) -> Any:
        if isinstance(value, str):
            text = _NAME_PLACEHOLDER.sub(spare, value) if invented else value
            # All at once, so a fake name put in for one person is not replaced again as another.
            return names.sub(lambda match: mapping[" ".join(match.group(0).split()).lower()], text) if names else text
        if isinstance(value, list):
            return [_walk(item) for item in value]
        if isinstance(value, dict):
            return {key: _walk(item) for key, item in value.items()}
        return value

    return _hide_contacts(_walk(case_input)), _hide_contacts(_walk(expected))


def _hide_contacts(value: Any) -> Any:
    """Emails and phone numbers never reach a model, so a written case must not expect them back."""
    if isinstance(value, str):
        return PHONE_RE.sub("[PHONE]", EMAIL_RE.sub("[EMAIL]", value))
    if isinstance(value, list):
        return [_hide_contacts(item) for item in value]
    if isinstance(value, dict):
        return {key: _hide_contacts(item) for key, item in value.items()}
    if type(value) is int and PHONE_RE.fullmatch(str(value)):
        return "[PHONE]"
    return value


def redact_real_case(case_input: Any, expected: Any) -> tuple[Any, Any]:
    """Redact a real log case. The same person keeps the same placeholder in input and expected."""
    mapping: dict[str, str] = {}
    for name in _person_names(case_input) + _person_names(expected):
        key = " ".join(name.split()).lower()
        if key not in mapping:
            mapping[key] = f"Person_{len(mapping) + 1}"

    def _walk(value: Any) -> Any:
        if isinstance(value, str):
            # Placeholders first: once a name is "[NAME]", which person it was is lost.
            text = value
            for name, placeholder in sorted(mapping.items(), key=lambda item: len(item[0]), reverse=True):
                text = re.sub(re.escape(name), placeholder, text, flags=re.I)
            text = scrub_text(text)
            return text.replace("[NAME]", next(iter(mapping.values()), "Person_1") if len(mapping) == 1 else "[NAME]")
        if isinstance(value, list):
            return [_walk(item) for item in value]
        if isinstance(value, dict):
            clean = {}
            for key, item in value.items():
                if str(key).lower() in _NAME_FIELDS and isinstance(item, str):
                    mapped = mapping.get(" ".join(item.split()).lower())
                    clean[key] = mapped or _walk(item)
                else:
                    clean[key] = _walk(item)
            return clean
        return value

    # Numbers too: a phone number typed without quotes is still a phone number.
    return _hide_contacts(_walk(case_input)), _hide_contacts(_walk(expected))


def case_for_sending(case: Any) -> tuple[Any, Any]:
    """A case's input and expected answer as any model may see them, whichever service it is on.

    Your own cases, from a file, from logs or edited by hand, have personal details removed.
    Written cases stay as written, because "[NAME]" in one changes how it scores.
    """
    source = str(case.source or "")
    if source in {"example", "design"}:
        return fakify_written_case(case.input, case.expected)  # Your wording: made-up names, no contacts.
    if source in {"synthetic", "reasoning-model"}:
        return case.input, case.expected  # Made up, so it names nobody.
    return redact_real_case(case.input, case.expected)


def scrub_for_sending(value: Any) -> Any:
    """The last check before any text leaves for a model. Every service uses this one.

    Names are handled earlier, by case_for_sending: here a real name and an invented one look the same.
    """
    return _hide_contacts(scrub_secrets(value))


def disguise_example(case_input: Any, expected: Any) -> tuple[Any, Any]:
    """Someone's own example, safe to show a model that will write more like it.

    Made-up names are used, not "[NAME]", because the model copies what it is shown.
    """
    fake_input, fake_expected = fakify_written_case(case_input, expected)
    return scrub(fake_input, hide_names=False), scrub(fake_expected, hide_names=False)


def scrub_secrets(value: Any) -> Any:
    """Remove secrets and contact details. Leave person names as written."""
    if isinstance(value, str):
        text = value
        text = EMAIL_RE.sub("[EMAIL]", text)
        text = SECRET_RE.sub("[SECRET]", text)
        text = BEARER_RE.sub(r"\1[SECRET]", text)
        text = JWT_RE.sub("[SECRET]", text)
        return text
    if isinstance(value, list):
        return [scrub_secrets(item) for item in value]
    if isinstance(value, dict):
        return {key: scrub_secrets(item) for key, item in value.items()}
    return value


def scrub(value: Any, *, hide_names: bool = True) -> Any:
    if isinstance(value, str):
        return scrub_text(value, hide_names=hide_names)
    if isinstance(value, list):
        return [scrub(v, hide_names=hide_names) for v in value]
    if isinstance(value, dict):
        clean = {}
        for key, item in value.items():
            lowered = str(key).lower()
            if hide_names and lowered in _NAME_FIELDS and isinstance(item, str) and item.strip():
                if item.strip() in _CATALOG_TERMS or item.strip() in _NAME_ALLOWLIST or item.strip().lower() in _DOMAIN_VALUES:
                    clean[key] = item
                else:
                    clean[key] = "[NAME]"
            elif lowered in _ADDRESS_FIELDS and isinstance(item, str) and item.strip():
                clean[key] = "[ADDRESS]"
            else:
                clean[key] = scrub(item, hide_names=hide_names)
        return clean
    return value
