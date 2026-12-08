import re
from pathlib import Path

from sentence_transformers import SentenceTransformer


def paragraph_chunks(paragraph, tokenizer, max_tokens):
    """Yield pieces of the original paragraph that fit in one embedding."""
    tokens = tokenizer(paragraph, add_special_tokens=False, return_offsets_mapping=True)
    offsets = tokens["offset_mapping"]

    # Each offset gives the start and end character of a token in the original text.
    for start in range(0, len(offsets), max_tokens):
        chunk_offsets = offsets[start:start + max_tokens]
        first_char = chunk_offsets[0][0]
        last_char = chunk_offsets[-1][1]
        yield paragraph[first_char:last_char]


def read_chunks(root, encoder):
    tokenizer = encoder.tokenizer
    max_tokens = encoder.max_seq_length - tokenizer.num_special_tokens_to_add(pair=False)
    chunks = []

    for path in sorted(root.rglob("*")):
        if not path.is_file() or path.suffix.lower() not in {".txt", ".md"}:
            continue

        document = path.read_text(encoding="utf-8-sig").strip()
        source = path.relative_to(root).as_posix()
        for number, paragraph in enumerate(re.split(r"\n\s*\n", document), start=1):
            for text in paragraph_chunks(paragraph, tokenizer, max_tokens):
                chunks.append({"source": source, "paragraph": number, "text": text})

    if len(chunks) < 3:
        raise ValueError(f"Provide at least three text chunks in .txt or .md lore files in {root}.")
    return chunks


class LoreIndex:
    def __init__(self, source_dir):
        self.encoder = SentenceTransformer("sentence-transformers/all-MiniLM-L6-v2", device="cpu")
        self.chunks = read_chunks(Path(source_dir), self.encoder)
        passages = [chunk["text"] for chunk in self.chunks]
        self.vectors = self._embed(passages)

    def _embed(self, text):
        return self.encoder.encode(text, normalize_embeddings=True, convert_to_tensor=True)

    def retrieve(self, question):
        """Return the three most similar passages, highest score first."""
        # The embeddings have unit length, so their dot product is cosine similarity.
        scores = self.vectors @ self._embed(question)
        matches = []
        for index in scores.topk(3).indices.tolist():
            matches.append({**self.chunks[index], "score": scores[index].item()})
        return matches


def rag_prompt(question, chunks):
    passages = [f"[{number}] {chunk['text']}" for number, chunk in enumerate(chunks, start=1)]
    context = "\n\n".join(passages)
    return (
        "Please answer the following question using ONLY the context provided. "
        "If the context is insufficient, say so.\n\n"
        f"Context:\n{context}\n\nQuestion:\n{question}\nAnswer:"
    )
