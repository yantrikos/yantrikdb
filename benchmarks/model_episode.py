"""Offline Model2Vec sensitivity check with the frozen episode policies."""

import argparse
import json
from pathlib import Path

from yantrikdb import YantrikDB

from temporal_expansion import dataset
from turn_replay import histories, summarize
from turn_transfer import history, read

MODELS = {
    "base": ("potion-base-8M", "bf8b056651a2c21b8d2565580b8569da283cab23", 256),
    "retrieval": ("potion-retrieval-32M", "6fc8051fab2a1e0ee76689cf08c853792ac285e7", 512),
}


def factory(cache, model):
    from model2vec import StaticModel

    name, revision, dim = MODELS[model]
    path = cache / f"models--minishlab--{name}" / "snapshots" / revision
    if not path.is_dir():
        raise FileNotFoundError(f"local snapshot required for {name} at {revision}")
    encoder = StaticModel.from_pretrained(path)
    if len(encoder.encode("dimension probe")) != dim:
        raise ValueError("wrong snapshot dimension")

    def open_empty():
        db = YantrikDB(":memory:", dim)
        db.set_embedder(encoder)
        return db

    return open_empty


if __name__ == "__main__":
    import tiktoken

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path)
    parser.add_argument("model", choices=MODELS)
    parser.add_argument("split", choices=["dev", "held", "transfer", "remainder"])
    parser.add_argument("--cache", type=Path, default=Path.home() / ".cache/huggingface/hub")
    parser.add_argument("--shards", type=int, default=1)
    parser.add_argument("--index", type=int, default=0)
    args = parser.parse_args()
    if not 0 <= args.index < args.shards:
        parser.error("invalid shard")
    part = slice(args.index, None, args.shards)
    if args.split in ("dev", "held"):
        data = histories(dataset(args.source, args.split)[part])
    else:
        data = map(history, read(args.source, args.split == "remainder")[part])
    stats = summarize(data, tiktoken.get_encoding("cl100k_base"), factory(args.cache, args.model))
    print(json.dumps(stats))
