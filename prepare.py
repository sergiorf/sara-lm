"""Build a small, deterministic Sara LM pilot corpus."""

import argparse
from array import array
import hashlib
import json
from pathlib import Path
import random
import sys

import pyarrow.parquet as parquet
from pypdf import PdfReader
from tokenizers import Tokenizer, decoders, models, pre_tokenizers, trainers


def engineering_sample(root):
    library = root / "Library" / "Electrical & Electronics Engineering"
    documents = sorted(library.rglob("*.pdf"))
    random.Random(42).shuffle(documents)
    sample = []
    seen = set()
    for path in documents[:30]:
        try:
            with path.open("rb") as stream:
                reader = PdfReader(stream)
                if reader.is_encrypted:
                    continue
                pages = reader.pages[8:56]
                text = "\n".join(page.extract_text() or "" for page in pages).strip()
        except Exception as error:
            print(f"Skipped PDF {path.name}: {type(error).__name__}", file=sys.stderr)
            continue
        if len(text) < 5000:
            continue
        digest = hashlib.sha256(" ".join(text.split()).encode()).digest()
        if digest in seen:
            continue
        seen.add(digest)
        sample.append((str(path.relative_to(root)), text))
        if len(sample) == 14:
            break
    if len(sample) < 5:
        raise ValueError(f"Only {len(sample)} engineering PDFs yielded enough text")
    return sample[2:], sample[:2]


def parquet_sample(root):
    for collection in ("FineMath", "FineWebEdu"):
        shards = sorted((root / collection).rglob("*.parquet"))
        if not shards:
            raise ValueError(f"No Parquet shards found for {collection}")
        for path in (shards[0], shards[-1]):
            for batch in parquet.ParquetFile(path).iter_batches(
                batch_size=32, columns=["text"]
            ):
                for text in batch.column(0).to_pylist():
                    if text and len(text.strip()) >= 100:
                        yield str(path.relative_to(root)), text[:16000]
                break


def write_split(path, documents, tokenizer):
    tokens = array("H")
    end_token = tokenizer.token_to_id("<|endoftext|>")
    for _, text in documents:
        tokens.extend(tokenizer.encode(text, add_special_tokens=False).ids)
        tokens.append(end_token)
    count = len(tokens)
    if sys.byteorder != "little":
        tokens.byteswap()
    path.write_bytes(tokens.tobytes())
    return count


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, default=Path(r"C:\Training"))
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=False)
    engineering_train, validation = engineering_sample(args.source)
    training = engineering_train + list(parquet_sample(args.source))

    tokenizer = Tokenizer(models.BPE())
    tokenizer.pre_tokenizer = pre_tokenizers.ByteLevel(add_prefix_space=False)
    tokenizer.decoder = decoders.ByteLevel()
    tokenizer.train_from_iterator(
        (text for _, text in training),
        trainers.BpeTrainer(
            vocab_size=8192,
            min_frequency=2,
            initial_alphabet=pre_tokenizers.ByteLevel.alphabet(),
            special_tokens=["<|endoftext|>"],
            show_progress=False,
        ),
    )
    tokenizer.save(str(args.out / "tokenizer.json"))
    manifest = {"vocab_size": tokenizer.get_vocab_size()}
    for name, documents in (("train", training), ("validation", validation)):
        manifest[name] = {
            "sources": sorted({path for path, _ in documents}),
            "documents": len(documents),
            "tokens": write_split(args.out / f"{name}.bin", documents, tokenizer),
        }
    (args.out / "manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    for name in ("train", "validation"):
        split = manifest[name]
        print(f"{name}: {split['documents']} documents, {split['tokens']:,} tokens")


if __name__ == "__main__":
    main()
