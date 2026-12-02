"""Train and persist the MovieHub recommender models.

Usage::

    python -m src.train            # fit + save models/
    python -m src.train --report   # also print the learned clusters

The Flask app loads these artefacts on boot; retraining is only needed when
``app/data/catalog.json`` changes.
"""

from __future__ import annotations

import argparse
import json
import os
import sys

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

from src.moviehub_ml import MovieHubEngine  # noqa: E402


def main() -> int:
    parser = argparse.ArgumentParser(description="Train the MovieHub ML models")
    parser.add_argument("--out", default=None, help="output directory (default: models/)")
    parser.add_argument("--report", action="store_true", help="print cluster report")
    args = parser.parse_args()

    print("🚀 Training MovieHub recommender …")
    engine = MovieHubEngine()
    out = engine.save(args.out)
    meta = engine.stats()

    print(f"   titles        : {meta['titles']} ({meta['movies']} movies, {meta['series']} series)")
    print(f"   vocabulary    : {meta['vocab_size']} TF-IDF features")
    print(f"   clusters (k)  : {meta['clusters']}")
    print(f"   k sweep       : {meta['k_scores']}")
    print(f"   silhouette    : {meta['silhouette']}")
    print(f"   SVD variance  : {meta['variance_ratio']:.1%}")
    print(f"   artefacts     : {out}")

    if args.report:
        print("\n🧩 Learned taste clusters")
        for cluster in engine.cluster_summary():
            print(
                f"   [{cluster['id']}] {cluster['size']:>3} titles · "
                f"{cluster['label']:<28} avg★ {cluster['avg_rating']} · "
                f"avg year {cluster['avg_year']}"
            )
            print(f"        mood: {cluster['mood']}")
            print(
                "        e.g. "
                + ", ".join(m["title"] for m in cluster["members"][:4])
            )

    with open(os.path.join(out, "model_meta.json"), "r", encoding="utf-8") as fh:
        print("\n✅ Saved:", json.load(fh)["trained_at"])
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
