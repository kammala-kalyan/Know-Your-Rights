"""
Build a FAISS index for one ablation configuration.

Example:
  python research/eval/build_index.py --out research/eval/indexes/statute_bge \
      --chunking statute --embedding BAAI/bge-m3

The index directory is later passed to RagConfig(store_dir=...).
"""

from __future__ import annotations

import argparse
import asyncio
import json
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from app.core.config import settings  # noqa: E402
from app.services.document_loader import load_data_dir_chunks  # noqa: E402
from app.services.embeddings import embed_texts  # noqa: E402
from app.services.vector_store import ensure_store, upsert_chunks  # noqa: E402


async def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True)
    ap.add_argument("--chunking", choices=["window", "statute"], default="window")
    ap.add_argument("--embedding", default=settings.local_embedding_model)
    ap.add_argument("--passage-prefix", default="")
    ap.add_argument("--data", default="app/data")
    ap.add_argument("--batch", type=int, default=32)
    ap.add_argument("--exclude", nargs="*", default=[], help="skip files whose name contains these strings")
    ap.add_argument("--files-list", default=None, help="keep only files named in this list (evaluated corpus)")
    args = ap.parse_args()

    settings.chunking_mode = args.chunking
    t0 = time.perf_counter()
    chunks = load_data_dir_chunks(Path(args.data), tuple(args.exclude))
    if args.files_list:
        keep = {l.strip() for l in Path(args.files_list).read_text(encoding="utf-8").splitlines()
                if l.strip() and not l.startswith("#")}
        chunks = [c for c in chunks if c.source in keep]
    t_chunk = time.perf_counter() - t0
    print(f"{len(chunks)} chunks ({args.chunking}) in {t_chunk:.1f}s")

    ensure_store(reset=True, store_dir=args.out)
    vectors: list[list[float]] = []
    t0 = time.perf_counter()
    texts = [c.text for c in chunks]
    for i in range(0, len(texts), args.batch):
        vectors.extend(
            await embed_texts(texts[i : i + args.batch], args.embedding, args.passage_prefix)
        )
        if (i // args.batch) % 20 == 0:
            print(f"  embedded {min(i + args.batch, len(texts))}/{len(texts)}")
    t_embed = time.perf_counter() - t0
    added = upsert_chunks(chunks, vectors, store_dir=args.out)

    info = {
        "chunking": args.chunking,
        "embedding": args.embedding,
        "passage_prefix": args.passage_prefix,
        "chunks": added,
        "chunking_seconds": round(t_chunk, 1),
        "embedding_seconds": round(t_embed, 1),
    }
    (Path(args.out) / "build_info.json").write_text(json.dumps(info, indent=2))
    print(info)


if __name__ == "__main__":
    asyncio.run(main())
