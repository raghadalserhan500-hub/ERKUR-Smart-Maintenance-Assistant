"""Evidence-grounded ERKUR ER 90-4 assistant (retrieve, then compose).

The answer is assembled only from text in the retrieved chunks and the simulated
project event file. No language model is used, so no procedure, setting or part
number can be generated that is not in the sources.
"""
import csv, os, re
from rag import BowRetriever, load_chunks, informative_terms
from entities import extract_entities

DISCLAIMER = ("Educational decision-support prototype using mixed-source ERKUR references and synthetic datasets. "
              "This is not an OEM operating/maintenance manual. Do not use it to operate, adjust, reset, isolate, "
              "or repair machinery; refer physical work to authorised site personnel and serial-specific OEM documents.")

# key: (label, trigger regex, extra search terms added to the Bag-of-Words query)
TOPICS = {
    "VACUUM_PERFORMANCE_LOSS": ("Vacuum performance loss", r"vacuum", "vacuum vacuum pump supply lines"),
    "COOLING_PERFORMANCE_LOSS": ("Cooling performance loss", r"cooling|chiller|coolant", "cooling cooling chiller utilities coolant"),
    "FORM_HEATING_INSTABILITY": ("Forming heating instability", r"heating|heater|form.{0,10}temperature", "heater heater banks temperature heating"),
    "AIR_SUPPLY_DROP": ("Air supply drop", r"air[ _-]?(supply|pressure)|compressed air|pneumatic", "compressed air pneumatic supply pressure"),
    "PUNCH_CUT_MISALIGNMENT": ("Punch/cut misalignment", r"punch.{0,12}(cut|misalign)|misalign|cutting station", "punch cutting station tooling"),
    "STACKING_FEED_JAM": ("Stacking/feed jam", r"stack|feed jam|jam", "stacking transfer mechanism sheet feed"),
}
NORMAL_LABEL = "No fault flagged (NORMAL)"

INTENTS = [
    ("spare_parts", r"spare|replacement part|part number|\bparts?\b", "spare parts purchasing original replacement supply"),
    ("manufacturer_support", r"(manufacturer|oem|erkur)\b.*\b(support|service|maintenance|contract|contact|help)|"
                             r"\b(technical support|maintenance support|service contract)",
     "manufacturer preventive maintenance service support contract technical"),
    ("general_info", r"general (machine )?info|about (the|this) (er ?90-4|machine)|what is (the |this )?(er ?90-4|erkur|machine)\??$|"
                     r"what does (the |this )?(er ?90-4|machine) do|tell me about (the |this )?(er ?90-4|machine)",
     "equipment identity manufacturer four station form punch cut stack function"),
]

PROCEDURE_REQUEST = re.compile(
    r"\b(bypass|defeat|jumper|override|disable)\b|"
    r"\b(open|remove|reach)\b.*\b(guard|running|interlock)|"
    r"\b(how (do|can|should|to)|steps?|procedure|instructions?)\b.*\b(reset|adjust|repair|replace|isolate|lock ?out|"
    r"start|shut ?down|disassemble|dismantle|remove|install|change|clear|clean|fix|calibrate|tighten)", re.I)

UNVERIFIED = [
    (r"how often|interval|frequency of|schedule", "a service, inspection or lubrication interval"),
    (r"part numbers?|\bp/n\b", "a spare-part number"),
    (r"\b(price|cost|how much)\b", "a price or repair cost"),
    (r"setpoint|set ?point|what (temperature|pressure|speed) should|should .* be set|correct setting", "a site operating setting"),
    (r"torque (value|setting)|tighten", "a tightening torque"),
    (r"lubricant|grease|oil (grade|type)", "a lubricant grade"),
]

SIM_CODES = {"SIM-101": "FORM_HEATING_INSTABILITY", "SIM-102": "VACUUM_PERFORMANCE_LOSS",
             "SIM-103": "PUNCH_CUT_MISALIGNMENT", "SIM-104": "STACKING_FEED_JAM",
             "SIM-105": "COOLING_PERFORMANCE_LOSS", "SIM-106": "AIR_SUPPLY_DROP"}

CLARIFY = ("Please name the subsystem or symptom, for example: vacuum, cooling/chiller, forming heater, air supply, "
           "punch/cut, stacking/feed, spare parts, or manufacturer support.")


def source_group(hit):
    provenance = hit.get("provenance", "").lower()
    if "EDUCATIONAL_PURCHASING_NOTE" in hit.get("status", ""):
        return "Manufacturer service information combined with an educational purchasing note"
    if provenance.startswith("manufacturer"):
        return "Manufacturer (OEM public information)"
    if "osha" in provenance:
        return "External safety reference (OSHA, not ERKUR)"
    if "visit" in provenance or "trade" in provenance:
        return "Observation or third-party listing (unverified)"
    return "Educational synthesis (NOT an OEM procedure)"


def sentences(text):
    return [s.strip() for s in re.split(r"(?<=[.!?])\s+(?=[A-Z'\"])", " ".join(text.split())) if s.strip()]


def best_sentences(text, terms, limit=2):
    parts = sentences(text)
    ranked = sorted(range(len(parts)), key=lambda i: (-len(terms & set(informative_terms(parts[i]))), i))
    return " ".join(parts[i] for i in sorted(ranked[:limit]))


def component_fields(text):
    """Read the labelled fields of an educational component chunk."""
    labels = [("Possible signs (not confirmed failures)", r"Observation / possible symptoms \(NOT confirmed machine failures\):"),
              ("Evidence to gather", r"Useful condition-monitoring and RAG evidence:"),
              ("Items to check against actual OEM drawings", r"Potential service items to verify against actual OEM drawings:"),
              ("Replacement caution", r"Spare-part and replacement planning note:")]
    out = []
    for name, pattern in labels:
        m = re.search(pattern + r"\s*(.*?)(?=\s*(?:Useful condition|Potential service|Spare-part and|Maintenance decision:)|\Z)",
                      text, flags=re.S)
        if m:
            out.append((name, " ".join(m.group(1).split())))
    return out


def compose_answer(lead, hits, query_terms, notes=(), min_share=0.4, limit=3):
    """Lay out the final Markdown answer from retrieved evidence, grouped by source type."""
    lines = [lead]
    chosen = [h for i, h in enumerate(hits) if i == 0 or h["score"] >= min_share * hits[0]["score"]][:limit]
    component = next((h for h in chosen if component_fields(h["snippet"])), None)
    groups = {}
    for h in chosen:
        if component_fields(h["snippet"]):
            if h is not component:
                continue
            body = [f"**{h['title']}** [{h['id']}]\n"]
            body += [f"- **{name}:** {value}" for name, value in component_fields(h["snippet"])]
            groups.setdefault(source_group(h), [])[:0] = body + [""]
        else:
            groups.setdefault(source_group(h), []).append(
                f"- {best_sentences(h['snippet'], query_terms)} [{h['id']}]")
    for group, body in groups.items():
        lines.append(f"##### {group}\n\n" + "\n".join(body).strip())
    if notes:
        lines.append("##### Important\n\n" + "\n".join(f"- {n}" for n in notes))
    return "\n\n".join(lines)


def plain_text(markdown):
    """Answer text for speech: no Markdown symbols or chunk IDs."""
    text = re.sub(r"\s*\[ER90-4-\d+\]", "", markdown or "")
    text = re.sub(r"^#+\s*(.*)$", r"\1.", text, flags=re.M)
    text = re.sub(r"^\s*-\s+", "", text.replace("**", ""), flags=re.M)
    return " ".join(text.split())


class MaintenanceAssistant:
    def __init__(self, chunks_path, k=4, min_score=2, events_path=None):
        self.ret = BowRetriever(load_chunks(chunks_path))
        self.k, self.min_score = k, min_score
        self.events = []
        if events_path and os.path.isfile(events_path):
            with open(events_path, newline="", encoding="utf-8-sig") as f:
                self.events = list(csv.DictReader(f))

    def answer(self, query, predicted_class=None, confidence=None):
        q = (query or "").strip()
        entities = extract_entities(q)
        result = {"query": q, "entities": entities, "predicted_class": predicted_class, "confidence": confidence,
                  "evidence": [], "search_text": "", "disclaimer": DISCLAIMER}

        def done(status, message, answer):
            result.update(status=status, message=message, answer=answer)
            return result

        if not q:
            return done("empty", "No question entered.", "Please enter a question about the ERKUR ER 90-4. " + CLARIFY)

        low = q.lower()
        topics = [k for k, (_, pattern, _) in TOPICS.items() if re.search(pattern, low)]
        for code in entities.get("fault_code", []):
            code_topic = SIM_CODES.get(code.upper())
            if code_topic and code_topic not in topics:
                topics.append(code_topic)
        intents = [(name, extra) for name, pattern, extra in INTENTS if re.search(pattern, low)]
        unverified = [label for pattern, label in UNVERIFIED if re.search(pattern, low)]
        procedure = bool(PROCEDURE_REQUEST.search(low))
        words = re.findall(r"[a-z0-9-]+", low)
        unknown_codes = [c for c in entities.get("fault_code", []) if c.upper() not in SIM_CODES]

        refers_to_prediction = bool(predicted_class) and bool(
            re.search(r"\b(this|that|the) (prediction|result|fault|class)\b|what (should|do) (i|we) (check|do)", low))
        vague = not (topics or intents or unverified or procedure or unknown_codes or informative_terms(q))
        single_word = len(words) <= 1 and not (topics or unknown_codes)
        if (single_word or vague) and not refers_to_prediction:
            return done("ambiguous", "The question is too vague to search safely.",
                        "I cannot tell which part of the machine you mean, so I will not guess. " + CLARIFY)

        if re.search(r"\b(price|cost|how much)\b", low) and not re.search(r"spare|\bparts?\b|repair|service", low):
            return done("no_evidence", "The knowledge base has no pricing information.",
                        "I do not have a verified price for this in the loaded sources, so I will not estimate one. "
                        "Ask ERKUR or an authorised supplier for a quotation.")

        # Prediction context is applied only when the question does not name its own topic.
        context = predicted_class if predicted_class in TOPICS else None
        if context and not topics and not intents and (refers_to_prediction or informative_terms(q)):
            if refers_to_prediction:
                topics = [context]

        extra = [TOPICS[t][2] for t in topics] + [e for _, e in intents]
        base = q
        if refers_to_prediction and predicted_class == "NORMAL":
            extra.append("condition-based maintenance monitoring alert triage")
        if procedure:
            extra.append("safety guards energy isolation operating procedure")
        if extra and (refers_to_prediction or any(n == "general_info" for n, _ in intents) or procedure):
            base = ""          # filler words in these phrasings would distort the ranking
        search_text = " ".join([base] + extra).strip()
        result["search_text"] = search_text
        hits = self.ret.search(search_text, self.k, self.min_score)
        if procedure:
            # Safety evidence leads; the named subsystem's reference follows it.
            safety = [h for h in self.ret.search("safety guards hazard energy isolation servicing procedure", 20)
                      if h["section"] == "safety"][:3]
            subsystem = self.ret.search(" ".join(TOPICS[t][2] for t in topics), 1) if topics else []
            hits = safety + subsystem
        elif any(n == "manufacturer_support" for n, _ in intents) and not topics:
            hits = [h for h in self.ret.search(search_text, 20, self.min_score)
                    if h["source"].startswith("OEM")][:self.k]
        elif any(n == "general_info" for n, _ in intents) and not topics:
            hits = [h for h in self.ret.search(search_text, 30, self.min_score)
                    if h["source"].startswith("OEM") and h["section"] in ("identity", "process", "specifications")][:self.k]
        result["evidence"] = hits

        if not hits:
            missing = (" This includes " + " and ".join(unverified) + ".") if unverified else ""
            return done("no_evidence", "No sufficiently relevant evidence was found.",
                        "The loaded ERKUR knowledge base does not contain enough relevant evidence to answer this, "
                        "so I will not guess." + missing + " Check the serial-specific OEM manual or ask authorised "
                        "maintenance staff.")

        notes = []
        for code in entities.get("fault_code", []):
            if code.upper() in SIM_CODES:
                notes.append(f"{code.upper()} is a synthetic code invented for this project "
                             f"({TOPICS[SIM_CODES[code.upper()]][0]}). It is not a real ERKUR controller code.")
            else:
                notes.append(f"I have no verified ERKUR meaning or reset procedure for code {code.upper()}.")
        if unverified:
            if procedure:
                notes.append(f"The loaded sources do not give a verified value for {' or '.join(unverified)}.")
            notes.append("Confirm it with ERKUR using the machine serial number.")
        if any(n == "spare_parts" for n, _ in intents):
            notes.append("No verified ER 90-4 part-number catalogue is loaded. Do not order from this answer alone.")
        measured = [v for k, vals in entities.items() if k not in ("machine_id", "fault_code") for v in vals]
        if measured:
            notes.append(f"Readings detected ({', '.join(measured)}) were not judged normal or abnormal: "
                         "no verified site limits are loaded.")
        if predicted_class:
            label = TOPICS[predicted_class][0] if predicted_class in TOPICS else NORMAL_LABEL
            prob = f", uncalibrated model probability {confidence:.0%}" if confidence is not None else ""
            notes.append(f"Model context: {label} for the next 6 hours{prob}. This is a statistical output from "
                         "synthetic data, not proof of a real machine fault or of a healthy machine.")

        if procedure:
            status, message = "restricted", "Step-by-step physical instructions are not provided."
            lead = ("**I cannot give steps for this.** No verified ER 90-4 operating or repair procedure is loaded, and "
                    "safeguards must never be bypassed. Stop and ask an authorised technician who has the "
                    "serial-specific OEM manual. Related safety evidence:")
        else:
            status, message = "ok", "Answer composed from the retrieved evidence below."
            if unverified:
                lead = f"**The sources do not give a verified value for {' or '.join(unverified)}.** Related evidence:"
            elif topics:
                names = " and ".join(TOPICS[t][0].lower() for t in topics)
                lead = (f"**{names[0].upper() + names[1:]}:** use the guidance below to plan an inspection. "
                        "It is not a confirmed diagnosis.")
            elif intents:
                lead = {"spare_parts": "**Spare parts: identify the exact part with ERKUR before any purchase.**",
                        "manufacturer_support": "**ERKUR publicly describes the following maintenance support.**",
                        "general_info": "**The ERKUR ER 90-4 is a thermoforming machine.** Its key documented features are summarised below.",
                        }[intents[0][0]]
            else:
                lead = "**Here is what the most relevant sources say about your question.**"
        query_terms = set(informative_terms(search_text))
        general = not procedure and not topics and any(n == "general_info" for n, _ in intents)
        return done(status, message, compose_answer(lead, hits, query_terms, notes,
                                                    min_share=0 if general else 0.4, limit=4 if general else 3))
