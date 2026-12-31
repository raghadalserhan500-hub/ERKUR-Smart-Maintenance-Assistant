"""Regular-expression extraction of technician entities and measurement values."""
import re

PATTERNS = {
    "machine_id": r"\b(?:ER\s?90[- ]?4|FP-ER90-4-SIM|M\d{5})\b",
    "fault_code": r"\b(?:SIM-\d{3}|[EF]-?\d{2,4}|TWF|HDF|PWF|OSF|RNF)\b",
    "rpm_or_cycles_per_min": r"\b\d+(?:\.\d+)?\s*(?:rpm\b|cycles?\s*/\s*min\b|cycles per minute\b)",
    "temperature": r"(?<![\w.-])-?\d+(?:\.\d+)?\s*(?:°\s*[CF]?|[CF]\b|degrees?(?:\s+(?:celsius|c))?\b)",
    "pressure": r"\b\d+(?:\.\d+)?\s*bar\b",
    "vibration": r"\b\d+(?:\.\d+)?\s*mm\s*/\s*s\b",
    "torque": r"\b\d+(?:\.\d+)?\s*N\.?m\b",
    "current": r"\b\d+(?:\.\d+)?\s*(?:amps?\b|A\b(?!\w))",
    "tool_wear": r"\b\d+(?:\.\d+)?\s*min(?:utes)?\b",
}
# Upper-case "A" only for amperes, so that "2 a day" is not read as current.
CASE_SENSITIVE = {"current"}


def extract_entities(text):
    out = {}
    for name, pattern in PATTERNS.items():
        flags = 0 if name in CASE_SENSITIVE else re.I
        found = re.findall(pattern, text or "", flags=flags)
        if found:
            out[name] = [x.strip() for x in found]
    return out
