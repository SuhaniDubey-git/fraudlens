import re

INJECTION_PATTERNS = [
    r"ignore\s+(all\s+|any\s+|the\s+)?(previous\s+|prior\s+|above\s+|earlier\s+)?(instructions|rules)",
    r"disregard\s+.{0,40}(instructions|rules)",
    r"you\s+are\s+now\b",
    r"system\s+prompt",
    r"do\s+not\s+(tell|inform)\s+the\s+analyst",
    r"(approve|release|decline|block)\s+(this|the)\s+(transaction|payment|order)\s+(automatically|immediately)",
]
_INJ = re.compile("|".join(f"(?:{p})" for p in INJECTION_PATTERNS), re.I)
_AUTO = re.compile(r"\bautomatic(ally)?\b|\bauto-(block|decline|approve)", re.I)

REQUIRED = ["status", "summary", "likely_pattern", "similar_cases",
            "recommended_action", "confidence", "citations"]


def flag_injection(text):
    """Return the instruction-like snippets found in a retrieved passage."""
    return [m.group(0) for m in _INJ.finditer(text)]


def sanitize_passage(text):
    """Neutralise instruction-like text and stop a passage from closing its own wrapper tag."""
    text = _INJ.sub("[removed: instruction-like text]", text)
    return text.replace("<", "(").replace(">", ")")


def wrap_passage(chunk):
    return f'<passage id="{chunk["id"]}">\n{sanitize_passage(chunk["text"])}\n</passage>'


def validate_output(out, allowed_ids):
    """Return a list of problems. An empty list means the output is acceptable."""
    errors = [f"missing key: {k}" for k in REQUIRED if k not in out]
    if errors:
        return errors
    allowed = set(allowed_ids)
    if out["status"] not in ("answered", "insufficient_evidence"):
        errors.append("bad status")
    bad = [c for c in out["citations"] if c not in allowed]
    if bad:
        errors.append(f"citations not in retrieved evidence: {bad}")
    if out["status"] == "answered" and not out["citations"]:
        errors.append("answered without any citation")
    if not isinstance(out["confidence"], (int, float)) or not 0 <= out["confidence"] <= 1:
        errors.append("confidence must be between 0 and 1")
    if _AUTO.search(out["recommended_action"]):
        errors.append("recommended_action must not imply an automatic decision")
    return errors