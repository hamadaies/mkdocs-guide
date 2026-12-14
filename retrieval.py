import os

os.environ.setdefault("OMP_NUM_THREADS", "1")
import hashlib
import re
from functools import lru_cache
from io import BytesIO
from pathlib import Path

import faiss
import numpy as np
import resvg_py
from markdown_it import MarkdownIt
from PIL import Image
from rank_bm25 import BM25Okapi
from sentence_transformers import SentenceTransformer

DOCS = Path("mkdocs/docs")
MINI = "sentence-transformers/all-MiniLM-L6-v2"
CLIP = "sentence-transformers/clip-ViT-B-32"
E5 = "intfloat/e5-small-v2"
CAP = 240


@lru_cache
def model(name):
    return SentenceTransformer(name, device="cpu")


def clean(s):
    s = re.sub(r"^ *\[[^\]]+\]: .*$", "", s, flags=re.M)
    s = re.sub(r"!?\[([^\]]+)\](?:\([^)]*\)|\[[^\]]*\])", r"\1", s)
    s = re.sub(r"^ *!!! +", "", s, flags=re.M)
    return re.sub(r"</?[A-Za-z][^>]*>", "", s).strip()


def sections(path):
    lines = path.read_text().splitlines()
    headings = {}
    for token in MarkdownIt().parse("\n".join(lines)):
        if token.level or not token.map or token.nesting < 0:
            continue
        start, stop = token.map
        block = "\n".join(lines[start:stop])
        if token.type == "heading_open":
            level = int(token.tag[1])
            headings = {k: v for k, v in headings.items() if k < level}
            headings[level] = block.lstrip("# ").strip()
            continue
        if token.type not in ("fence", "code_block"):
            block = clean(block)
        if block:
            yield " > ".join(headings.values()), block


def chunks(style="heading"):
    tok = model(MINI).tokenizer
    for path in sorted((DOCS / "user-guide").glob("*.md")):
        blocks = list(sections(path))
        if style == "fixed":
            flat = []
            previous = None
            for heading, body in blocks:
                if heading != previous:
                    flat.append(heading)
                flat.append(body)
                previous = heading
            blocks = [("", "\n\n".join(flat))]
        buf = ""
        last = None
        for title, block in blocks:
            prefix = f"{path.name} | {title}\n"
            if last != prefix and buf:
                yield last + buf
                buf = ""
            last = prefix
            merged = (buf + "\n\n" + block).strip()
            if len(tok(prefix + merged, verbose=False).input_ids) <= CAP:
                buf = merged
                continue
            if buf:
                yield prefix + buf
            buf = block
            while True:
                offsets = tok(
                    prefix + buf, return_offsets_mapping=True, verbose=False
                ).offset_mapping
                if len(offsets) <= CAP:
                    break
                end = offsets[CAP - 2][1] - len(prefix)
                assert end > 0
                yield prefix + buf[:end]
                buf = buf[end:].lstrip()
        if buf:
            yield last + buf


def terms(s):
    return re.findall(r"\w+(?:[.-]\w+)*", s.lower())


class Index:
    def __init__(self, texts, name=MINI, images=False):
        self.texts = texts
        self.encoder = model(name)
        self.name = name
        key = hashlib.sha256(str((name, CAP, texts)).encode())
        if images:
            for path in texts:
                key.update(path.read_bytes())
        else:
            self.lex = BM25Okapi(list(map(terms, texts)))
        cache = Path(".cache") / (key.hexdigest() + ".npy")
        cache.parent.mkdir(exist_ok=True)
        if not cache.exists():
            data = [load_image(p) for p in texts] if images else texts
            np.save(cache, self.encode(data))
        vectors = np.load(cache, allow_pickle=False)
        self.db = faiss.IndexFlatIP(vectors.shape[1])
        self.db.add(vectors)

    def encode(self, data, query=False):
        if self.name == E5:
            prefix = "query: " if query else "passage: "
            data = [prefix + s for s in data]
        return self.encoder.encode(
            data, normalize_embeddings=True, show_progress_bar=False
        )

    def rank(self, query, mode="dense"):
        if mode not in ("dense", "bm25", "fusion") or (
            mode != "dense" and not hasattr(self, "lex")
        ):
            raise ValueError(
                "Use dense search for images and dense, bm25 or fusion for text"
            )
        if mode != "bm25":
            _, ids = self.db.search(
                self.encode([query], query=True), min(20, len(self.texts))
            )
            dense = ids[0].tolist()
            if mode == "dense":
                return dense
        scores = self.lex.get_scores(terms(query))
        lexical = [int(i) for i in np.argsort(-scores)[:20] if scores[i] > 0]
        if mode == "bm25":
            return lexical
        fused = {}
        for ranking in (dense, lexical):
            for rank, i in enumerate(ranking, 1):
                fused[i] = fused.get(i, 0) + 1 / (60 + rank)
        return sorted(fused, key=fused.get, reverse=True)


@lru_cache
def guides():
    return Index(list(chunks()))


def load_image(path):
    if path.suffix == ".svg":
        path = BytesIO(
            resvg_py.svg_to_bytes(
                svg_string=path.read_text().replace('pt"', 'px"'), background="#ffffff"
            )
        )
    with Image.open(path) as img:
        return img.convert("RGB")


@lru_cache
def pictures():
    return Index(
        sorted(p for p in (DOCS / "img").iterdir() if p.suffix in {".png", ".svg"}),
        CLIP,
        True,
    )


def _image_caption(path):
    name = path.name
    stem = path.stem.replace("_", " ").replace("-", " ")
    alts = []
    for md in sorted(DOCS.rglob("*.md")):
        text = md.read_text()
        if name not in text:
            continue
        for m in re.finditer(r"!\[([^\]]*)\]\([^)]*" + re.escape(name) + r"\)", text):
            alt = m.group(1).strip()
            if alt.lower() not in ("", "screenshot"):
                alts.append(re.sub(r"(?<=[a-z])(?=[A-Z])", " ", alt))
        for m in re.finditer(
            r'<img[^>]*' + re.escape(name) + r'[^>]*alt="([^"]+)"', text
        ):
            alts.append(re.sub(r"(?<=[a-z])(?=[A-Z])", " ", m.group(1).strip()))
    return " — ".join([stem] + list(dict.fromkeys(alts)))


@lru_cache
def _picture_captions():
    pics = pictures()
    captions = [_image_caption(p) for p in pics.texts]
    return model(MINI).encode(
        captions, normalize_embeddings=True, show_progress_bar=False
    )


def match_images(query, k=2, min_clip=0.22, min_caption=0.40):
    """Return image filenames matching both CLIP visuals and doc caption semantics."""
    pics = pictures()
    scores, ids = pics.db.search(pics.encode([query], query=True), len(pics.texts))
    topic = re.sub(
        r"^(?:please\s+)?(?:can you\s+)?(?:show|find|display|give|get)(?:\s+me)?\s+",
        "",
        query.strip(),
        flags=re.I,
    )
    topic = re.sub(
        r"\b(?:from|in)\s+the\s+mkdocs\s+(?:user\s+)?(?:guide|docs|documentation)\b",
        "",
        topic,
        flags=re.I,
    )
    topic = re.sub(
        r"^(?:a|an|the)\s+(?:screenshot|image|picture|photo|diagram|visual)s?\s+(?:of|showing|for)\s+",
        "",
        topic.strip(),
        flags=re.I,
    )
    topic = re.sub(
        r"\b(?:screenshot|image|picture|photo|visual)s?\b", "", topic, flags=re.I
    )
    topic = re.sub(r"\bmkdocs(?:\.yml)?\b", "", topic, flags=re.I)
    topic = re.sub(r"\s+", " ", topic).strip(" .?!") or query
    q_vec = model(MINI).encode(
        [topic], normalize_embeddings=True, show_progress_bar=False
    )[0]
    cap_vecs = _picture_captions()
    matched = []
    for clip_score, idx in zip(scores[0], ids[0]):
        cs = float(clip_score)
        ms = float(cap_vecs[idx] @ q_vec)
        if cs >= min_clip and ms >= min_caption:
            matched.append((cs + 0.5 * ms, pics.texts[idx].name))
    matched.sort(reverse=True)
    return [name for _, name in matched[:k]]
