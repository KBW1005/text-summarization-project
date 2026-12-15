import re
import hashlib

BOILER = re.compile(r"(advertisement|photo:|image caption|read more|share this|follow us|subscribe)", re.I)


def clean_article(text):
    """Remove boilerplate lines and duplicate paragraphs."""
    seen, out = set(), []
    for para in [q.strip() for q in str(text).split("\n") if q.strip()]:
        if len(para.split()) < 6 or BOILER.search(para):
            continue
        key = hashlib.md5(re.sub(r"\W+", "", para.lower()).encode()).hexdigest()
        if key not in seen:
            seen.add(key)
            out.append(para)
    return " ".join(out)


def clean_text(text):
    """Collapse whitespace."""
    text = str(text) if text is not None else ""
    return re.sub(r"\s+", " ", text).strip()


def split_sents(text):
    """Split text into sentences, dropping very short fragments."""
    return [s for s in re.split(r"(?<=[.!?])\s+", str(text).strip()) if len(s.split()) > 3]
