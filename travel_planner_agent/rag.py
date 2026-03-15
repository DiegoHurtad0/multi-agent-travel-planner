from dataclasses import dataclass
from pathlib import Path
from typing import List, Tuple

from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity


def chunk_with_overlap(text: str, max_chars: int = 900, overlap_chars: int = 120) -> List[str]:
    max_chars = max(200, int(max_chars))
    overlap_chars = max(0, min(int(overlap_chars), max_chars // 2))
    paras = [p.strip() for p in text.split("\n\n") if p.strip()]
    chunks: List[str] = []
    buf = ""
    for p in paras:
        if not buf:
            buf = p
        elif len(buf) + 2 + len(p) <= max_chars:
            buf += "\n\n" + p
        else:
            chunks.append(buf[:max_chars])
            tail = buf[max(0, len(buf) - overlap_chars):]
            buf = tail + "\n\n" + p
            while len(buf) > max_chars:
                chunks.append(buf[:max_chars])
                tail = buf[max(0, max_chars - overlap_chars):max_chars]
                buf = tail + buf[max_chars:]
    if buf:
        chunks.append(buf[:max_chars])
    return chunks


@dataclass
class RetrievedChunk:
    doc_id: str
    score: float
    text: str


class TfidfRAGIndex:
    def __init__(self, chunks: List[Tuple[str, str]]):
        self.chunks = chunks
        self.vectorizer = TfidfVectorizer(stop_words="english", max_features=40000)
        corpus = [t for _, t in chunks]
        self.matrix = self.vectorizer.fit_transform(corpus) if corpus else None

    def query(self, q: str, k: int = 5) -> List[RetrievedChunk]:
        if not self.chunks or self.matrix is None:
            return []
        qv = self.vectorizer.transform([q])
        sims = cosine_similarity(qv, self.matrix)[0]
        idxs = sims.argsort()[::-1][:k]
        out: List[RetrievedChunk] = []
        for i in idxs:
            doc_id, text = self.chunks[i]
            out.append(RetrievedChunk(doc_id=doc_id, score=float(sims[i]), text=text))
        return out


def build_kb_index(kb_path: Path, chunk_chars: int = 900, overlap_chars: int = 120) -> TfidfRAGIndex:
    text = kb_path.read_text(encoding="utf-8", errors="ignore") if kb_path.exists() else ""
    chunks = chunk_with_overlap(text, max_chars=chunk_chars, overlap_chars=overlap_chars)
    labeled = [(f"{kb_path.name}#chunk{i}", c) for i, c in enumerate(chunks)]
    return TfidfRAGIndex(labeled)
