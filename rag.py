"""Frequency Bag-of-Words retrieval ranked by raw dot-product similarity."""
import csv, re
from collections import Counter

# Ordinary function words, plus words that name the machine itself and so
# appear in almost every chunk (they cannot tell one chunk from another).
STOPWORDS = set("""a an the is are was were be been am to of in on at for and or if it its this that these those
with as by from then than do does did what how when where which who why should can could would will may might
i my me we our you your they their there here often ever any some about into over under more most please tell give show
explain available evidence information info has have had not no
er erkur 90 4 machine machines thermoforming thermoformer""".split())

# Words that do not identify a topic on their own.
GENERIC = {"problem", "issue", "wrong", "broken", "help", "check", "need", "know", "work", "thing",
           "something", "fault", "error", "bad", "stop", "stopp", "fix", "see", "get", "look",
           "happen", "mean", "say", "prediction", "predict", "result", "current", "next"}


def stem(token):
    """Small suffix stemmer so that e.g. service/services and heat/heating match."""
    t = token
    if len(t) > 4 and t.endswith("ies"):
        t = t[:-3] + "y"
    elif len(t) > 3 and t.endswith("s") and not t.endswith(("ss", "us", "is")):
        t = t[:-1]
    if len(t) > 6 and t.endswith("ation"):
        t = t[:-3]
    for suffix in ("ing", "ed"):
        if len(t) > len(suffix) + 2 and t.endswith(suffix):
            t = t[:-len(suffix)]
            break
    if len(t) > 3 and t.endswith("e"):
        t = t[:-1]
    return t


_STOP = STOPWORDS | {stem(w) for w in STOPWORDS}
_GENERIC = GENERIC | {stem(w) for w in GENERIC}


def tokenize(text):
    out = []
    for word in re.findall(r"[a-z0-9]+", str(text).lower()):
        if word not in _STOP:
            s = stem(word)
            if s not in _STOP:
                out.append(s)
    return out


def informative_terms(text):
    return [t for t in dict.fromkeys(tokenize(text)) if t not in _GENERIC and not t.isdigit() and len(t) > 1]


def load_chunks(path):
    """Load the structured ERKUR text chunk file or a standard chunk CSV."""
    if path.lower().endswith(".txt"):
        with open(path, encoding="utf-8-sig") as f:
            raw = f.read()
        chunks = []
        for cid, body in re.findall(r"\[CHUNK_ID:\s*(.*?)\](.*?)(?=\[CHUNK_ID:|\Z)", raw, flags=re.S):
            def field(name):
                m = re.search(rf"^\[{name}:\s*(.*?)\]\s*$", body, flags=re.M)
                return m.group(1).strip() if m else ""
            body_only = body.split("[END_CHUNK]")[0]   # drops banners between chunks
            content = re.search(r"\[CONTENT\]\s*(.*?)(?=\[IMPORTANT_NOTE\]|\Z)", body_only, flags=re.S)
            note = re.search(r"\[IMPORTANT_NOTE\]\s*(.*)", body_only, flags=re.S)
            chunks.append({"id": cid.strip(), "source": field("SOURCE_ID") or "ERKUR reference",
                           "section": field("TOPIC"), "title": field("TITLE"), "keywords": field("KEYWORDS"),
                           "text": content.group(1).strip() if content else body_only.strip(),
                           "note": note.group(1).strip() if note else "",
                           "provenance": field("PROVENANCE"), "status": field("STATUS"),
                           "machine": field("MACHINE")})
        urls = dict(re.findall(r"^([A-Z0-9-]+) \| (https?://\S+)", raw, flags=re.M))
        for c in chunks:
            c["url"] = next((u for k, u in urls.items() if c["source"].startswith(k)), "")
    else:
        with open(path, newline="", encoding="utf-8-sig") as f:
            rows = list(csv.DictReader(f))
        chunks = []
        for i, row in enumerate(rows):
            text = (row.get("text") or row.get("content") or "").strip()
            if text:
                chunks.append({"id": row.get("chunk_id") or str(i), "source": row.get("source", "unknown"),
                               **{k: row.get(k, "") for k in ("section", "title", "keywords", "provenance",
                                                              "status", "machine", "url", "note")},
                               "text": text})
    if not chunks:
        raise ValueError(f"No chunks found in {path}")
    return chunks


def is_answer_evidence(chunk):
    """Chunks about the chatbot itself (examples, question banks) are not machine evidence."""
    return chunk.get("section") not in ("rag", "dataset") and not chunk.get("title", "").startswith("Example:")


class BowRetriever:
    def __init__(self, chunks):
        self.chunks = chunks
        self.searchable = [i for i, c in enumerate(chunks) if is_answer_evidence(c)]
        docs = {i: tokenize(self._doc(chunks[i])) for i in self.searchable}
        self.vocab = sorted({t for d in docs.values() for t in d})
        self.index = {t: i for i, t in enumerate(self.vocab)}
        self.vectors = {i: self._vec_from(d) for i, d in docs.items()}
        self.norms = {i: sum(x * x for x in v) ** 0.5 for i, v in self.vectors.items()}

    @staticmethod
    def _doc(c):
        text = c.get("text", "")
        # Identical boilerplate in every component chunk would inflate word counts.
        text = re.sub(r"but actual fitted hardware.*?verified\.", "", text, flags=re.S)
        text = re.sub(r"Maintenance decision:.*", "", text, flags=re.S)
        return f"{c.get('title', '')} {c.get('keywords', '')} {text}"

    def _vec_from(self, tokens):
        v = [0] * len(self.vocab)
        for token, count in Counter(tokens).items():
            if token in self.index:
                v[self.index[token]] = count
        return v

    def search(self, query, k=4, min_score=1):
        q = self._vec_from(tokenize(query))
        qn = sum(x * x for x in q) ** 0.5
        wanted = informative_terms(query)
        known = [t for t in wanted if t in self.index]
        # Refuse when most topic words never occur in the knowledge base.
        if not qn or not known or len(known) * 2 < len(wanted):
            return []
        scored = []
        for i, v in self.vectors.items():
            raw = sum(a * b for a, b in zip(q, v))
            if raw >= min_score and any(v[self.index[t]] for t in known):
                scored.append((raw, raw / (qn * self.norms[i]), i))
        scored.sort(key=lambda x: (-x[0], -x[1], x[2]))
        out = []
        for raw, cos, i in scored[:k]:
            c = self.chunks[i]
            out.append({"score": raw, "cosine_score": round(cos, 4), "snippet": c["text"],
                        **{key: c.get(key, "") for key in ("id", "source", "section", "title",
                                                           "provenance", "status", "url", "note")}})
        return out
