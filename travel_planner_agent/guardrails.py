import re
from typing import Dict, Tuple

EMAIL_RE = re.compile(r"\b[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,}\b")
PHONE_RE = re.compile(r"(?:\+?\d{1,3}[\s-]?)?(?:\(?\d{2,3}\)?[\s-]?)?\d{3}[\s-]?\d{4}")

class ToolExecutionError(RuntimeError):
    pass

def redact_pii(text: str) -> Tuple[str, Dict[str, int]]:
    redactions = {"email": 0, "phone": 0}
    out = text
    for pat, k in [(EMAIL_RE, "email"), (PHONE_RE, "phone")]:
        matches = pat.findall(out)
        if matches:
            redactions[k] += len(matches)
            out = pat.sub("[REDACTED_PII]", out)
    return out, redactions
