import torch
from transformers import AutoTokenizer, AutoModelForSeq2SeqLM

MODELS = {
    "distilbart": "sshleifer/distilbart-cnn-12-6",
    "bart": "facebook/bart-large-cnn",
    "pegasus": "google/pegasus-cnn_dailymail",
}
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")


def load(name):
    tok = AutoTokenizer.from_pretrained(MODELS[name])
    model = AutoModelForSeq2SeqLM.from_pretrained(MODELS[name]).to(DEVICE).eval()
    return tok, model


def chunk_text(text, tok, max_tokens=900, overlap=64):
    max_tokens = min(max_tokens, tok.model_max_length, 1024)
    ids = tok.encode(text, add_special_tokens=False)
    step = max_tokens - overlap
    starts = range(0, max(len(ids) - overlap, 1), step)
    return [tok.decode(ids[i:i + max_tokens]) for i in starts]


def _generate(texts, tok, model, max_len, min_len, beams):
    enc = tok(texts, return_tensors="pt", padding=True,
              truncation=True, max_length=1024).to(DEVICE)
    with torch.no_grad():
        out = model.generate(**enc, max_length=max_len, min_length=min_len,
                             num_beams=beams, early_stopping=True)
    return tok.batch_decode(out, skip_special_tokens=True)


def summarize_long(text, tok, model, max_len=90, min_len=30, beams=4, overlap=64):
    chunks = chunk_text(text, tok, overlap=overlap)
    parts = []
    for i in range(0, len(chunks), 4):
        parts += _generate(chunks[i:i + 4], tok, model, max_len, min_len, beams)
    merged = " ".join(parts)
    if len(chunks) > 1:
        merged = _generate([merged], tok, model, max_len, min_len, beams)[0]
    return merged
