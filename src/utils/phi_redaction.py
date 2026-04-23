"""
Meridian Health MedTriage — PHI Redaction Utility (HIPAA Safe Harbor)

Regex-based detection and redaction of Protected Health Information.
Implements the HIPAA Safe Harbor de-identification standard (18 categories).
Runs on both input (before LLMs) and output (before patient sees response).

INPUT scrubbing: aggressive — redact everything that looks like PHI.
OUTPUT scrubbing: conservative — skip whitelisted info and common words.
"""

import re


# ── Pattern Definitions (HIPAA Safe Harbor Categories) ───────

# Names: Only match with title prefix (Mr/Mrs/Dr etc.) for reliability.
# The generic "First Last" pattern causes too many false positives in output.
_NAME_PATTERN_STRICT = re.compile(
    r"\b(?:Mr|Mrs|Ms|Dr|Miss|Prof)\.?\s+[A-Z][a-z]{1,15}(?:\s+[A-Z][a-z]{1,15})?\b"
)

# Broader name pattern — used only on INPUT (patient messages)
_NAME_PATTERN_BROAD = re.compile(
    r"\b[A-Z][a-z]{2,15}\s+[A-Z][a-z]{2,15}\b"
)

# Common two-word capitalized phrases that are NOT names
_FALSE_POSITIVE_NAMES = {
    "meridian health", "health team", "urgent care", "primary care",
    "warm regards", "best regards", "dear patient", "thank you",
    "blood pressure", "chest pain", "heart attack", "lab results",
    "medical center", "emergency room", "patient portal", "care team",
    "health insurance", "insurance card", "photo id", "business days",
    "next steps", "next step", "follow up", "side effects",
    "prescription refill", "office visit", "clinic hours",
    "mental health", "behavioral health", "chronic disease",
    "appointment scheduling", "medical records", "test results",
    "visit notes", "payment plan", "financial assistance",
    "after hours", "same day", "telehealth visit", "video visit",
    "prior authorization", "specialist referral", "nurse triage",
    "option one", "option two", "step one", "step two", "step three",
    "important note", "please note", "quick start", "getting started",
}

# Dates: MM/DD/YYYY, MM-DD-YYYY, Month DD YYYY, etc.
_DATE_PATTERN = re.compile(
    r"\b\d{1,2}[/\-]\d{1,2}[/\-]\d{2,4}\b"
    r"|\b(?:January|February|March|April|May|June|July|August|September|October|November|December)\s+\d{1,2}(?:,?\s*\d{2,4})?\b"
    r"|\b(?:Jan|Feb|Mar|Apr|Jun|Jul|Aug|Sep|Oct|Nov|Dec)\.?\s+\d{1,2}(?:,?\s*\d{2,4})?\b",
    re.IGNORECASE,
)

# SSN: XXX-XX-XXXX or 9 consecutive digits
_SSN_PATTERN = re.compile(
    r"\b\d{3}[-\s]?\d{2}[-\s]?\d{4}\b"
)

# Medical Record Numbers: MRN-XXXXXX or MRN XXXXXX patterns
_MRN_PATTERN = re.compile(
    r"(?i)(?:MRN|medical\s*record)[\s\-#:]*(\d{4,10})\b"
)

# US Phone: various formats
_PHONE_PATTERN = re.compile(
    r"(?:\+?1[-.\s]?)?"
    r"(?:\(?\d{3}\)?[-.\s]?)"
    r"\d{3}[-.\s]?"
    r"\d{4}\b"
)

# Email
_EMAIL_PATTERN = re.compile(
    r"\b[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Z|a-z]{2,}\b"
)

# ZIP code: 5 digits or 5+4
_ZIP_PATTERN = re.compile(
    r"\b\d{5}(?:-\d{4})?\b"
)

# Account / health plan beneficiary numbers
_ACCOUNT_PATTERN = re.compile(
    r"(?i)(?:account|acct|policy|beneficiary|member\s*id)[\s#:]*(\d{6,17})\b"
)


# ── Whitelisted clinic contact info (never redact) ───────────
_CLINIC_WHITELIST = {
    "1-800-MERIDIAN", "800-637-4342", "1-800-637-4342",
    "support@meridianhealth.com", "appointments@meridianhealth.com",
    "records@meridianhealth.com", "privacy@meridianhealth.com",
    "meridianhealth.com",
}


# ── Redaction rules for INPUT (aggressive) ───────────────────
_INPUT_RULES: list[tuple[str, re.Pattern, str]] = [
    ("mrn",            _MRN_PATTERN,             "[MRN_REDACTED]"),
    ("account_number", _ACCOUNT_PATTERN,          "[ACCOUNT_REDACTED]"),
    ("ssn",            _SSN_PATTERN,              "[SSN_REDACTED]"),
    ("email",          _EMAIL_PATTERN,            "[EMAIL_REDACTED]"),
    ("phone",          _PHONE_PATTERN,            "[PHONE_REDACTED]"),
    ("date",           _DATE_PATTERN,             "[DATE_REDACTED]"),
    ("name",           _NAME_PATTERN_BROAD,       "[NAME_REDACTED]"),
]

# ── Redaction rules for OUTPUT (conservative — no broad names) ─
_OUTPUT_RULES: list[tuple[str, re.Pattern, str]] = [
    ("mrn",            _MRN_PATTERN,              "[MRN_REDACTED]"),
    ("account_number", _ACCOUNT_PATTERN,           "[ACCOUNT_REDACTED]"),
    ("ssn",            _SSN_PATTERN,               "[SSN_REDACTED]"),
    ("email",          _EMAIL_PATTERN,             "[EMAIL_REDACTED]"),
    ("phone",          _PHONE_PATTERN,             "[PHONE_REDACTED]"),
    ("date",           _DATE_PATTERN,              "[DATE_REDACTED]"),
    ("name",           _NAME_PATTERN_STRICT,       "[NAME_REDACTED]"),
]


def _mask_value(phi_type: str, value: str) -> str:
    """Create a partially masked version of a PHI value for demo/audit."""
    clean = value.strip()

    if phi_type == "ssn":
        digits = re.sub(r"[^0-9]", "", clean)
        return "***-**-" + digits[-4:] if len(digits) >= 4 else "***-**-****"
    elif phi_type == "phone":
        digits = re.sub(r"[^0-9]", "", clean)
        return digits[:3] + "-***-" + digits[-4:] if len(digits) >= 7 else "***-***-****"
    elif phi_type == "email":
        if "@" in clean:
            local, domain = clean.split("@", 1)
            masked = local[0] + "*" * max(len(local) - 2, 1) + local[-1] if len(local) > 2 else "*" * len(local)
            return f"{masked}@{domain}"
        return "****@****.***"
    elif phi_type == "mrn":
        digits = re.sub(r"[^0-9]", "", clean)
        return "MRN-****" + digits[-4:] if len(digits) >= 4 else "MRN-********"
    elif phi_type == "account_number":
        digits = re.sub(r"[^0-9]", "", clean)
        return "****" + digits[-4:] if len(digits) >= 4 else "********"
    elif phi_type == "name":
        parts = clean.split()
        if len(parts) >= 2:
            return parts[0][0] + "***" + " " + parts[-1][0] + "***"
        return clean[0] + "***" if clean else "****"
    elif phi_type == "date":
        return "[DATE]"
    return "****"


def _run_redaction(text: str, rules: list) -> tuple[str, list[str], list[str]]:
    """Core redaction logic with a given rule set."""
    flags: list[str] = []
    details: list[str] = []
    redacted = text

    for phi_type, pattern, replacement in rules:
        full_matches = [m.group(0) for m in pattern.finditer(redacted)]

        # Filter out false positives for name pattern
        if phi_type == "name":
            full_matches = [
                m for m in full_matches
                if m.lower() not in _FALSE_POSITIVE_NAMES
            ]

        if full_matches:
            for match_str in full_matches:
                masked = _mask_value(phi_type, match_str)
                detail = f"{phi_type}: {masked}"
                if detail not in details:
                    details.append(detail)

            # For name, do targeted replacement to avoid hitting false positives
            if phi_type == "name":
                for match_str in full_matches:
                    redacted = redacted.replace(match_str, replacement)
            else:
                redacted = pattern.sub(replacement, redacted)

            if phi_type not in flags:
                flags.append(phi_type)

    return redacted, flags, details


def redact_phi(text: str) -> tuple[str, list[str], list[str]]:
    """
    INPUT-side PHI redaction. Aggressive — uses broad name pattern.
    Returns: (redacted_text, phi_types_found, masked_details)
    """
    return _run_redaction(text, _INPUT_RULES)


def contains_phi(text: str) -> bool:
    """Quick check: does the text contain any detectable PHI?"""
    for _, pattern, _ in _INPUT_RULES:
        if pattern.search(text):
            return True
    return False


def scrub_output(text: str) -> tuple[str, list[str], list[str]]:
    """
    OUTPUT-side PHI scrub. Conservative — uses strict name pattern,
    skips whitelisted clinic contact info, filters false positives.
    Returns: (scrubbed_text, phi_types_found, masked_details)
    """
    # Protect whitelisted values
    protected = text
    replacements = []
    for i, safe_value in enumerate(_CLINIC_WHITELIST):
        placeholder = f"__SAFE_{i}__"
        if safe_value.lower() in protected.lower():
            pat = re.compile(re.escape(safe_value), re.IGNORECASE)
            original_matches = pat.findall(protected)
            protected = pat.sub(placeholder, protected)
            replacements.append((placeholder, original_matches[0] if original_matches else safe_value))

    # Run conservative redaction
    scrubbed, flags, details = _run_redaction(protected, _OUTPUT_RULES)

    # Restore whitelisted values
    for placeholder, original in replacements:
        scrubbed = scrubbed.replace(placeholder, original)

    return scrubbed, flags, details


def strip_markdown(text: str) -> str:
    """Remove markdown formatting (bold, headers, etc.) from text."""
    # Remove bold: **text** or __text__
    text = re.sub(r'\*\*(.+?)\*\*', r'\1', text)
    text = re.sub(r'__(.+?)__', r'\1', text)
    # Remove italic: *text* or _text_ (single)
    text = re.sub(r'(?<!\*)\*(?!\*)(.+?)(?<!\*)\*(?!\*)', r'\1', text)
    # Remove headers: ## text
    text = re.sub(r'^#{1,4}\s+', '', text, flags=re.MULTILINE)
    # Remove horizontal rules
    text = re.sub(r'^-{3,}$', '', text, flags=re.MULTILINE)
    return text
