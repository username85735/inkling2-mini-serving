#!/usr/bin/env python3
"""Build prompt sets from Open-PerfectBlend (https://huggingface.co/datasets/mlabonne/open-perfectblend).
usage: prompts.py PARQUET_GLOB OUT_TRAIN.jsonl OUT_EVAL.jsonl [--n 20000] [--n-eval 200] [--seed 0]
Stratified by source with a cap so math does not dominate; first human turn only."""
import argparse
import glob
import json
import random

import pyarrow.parquet as pq

CAPS = {"meta-math/MetaMathQA": 0.14, "microsoft/orca-math-word-problems-200k": 0.08}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("parquet")
    ap.add_argument("train")
    ap.add_argument("eval")
    ap.add_argument("--n", type=int, default=20000)
    ap.add_argument("--n-eval", type=int, default=200)
    ap.add_argument("--seed", type=int, default=0)
    a = ap.parse_args()
    rows = []
    for f in sorted(glob.glob(a.parquet)):
        t = pq.read_table(f, columns=["conversations", "source"]).to_pylist()
        rows.extend(t)
    rnd = random.Random(a.seed)
    by = {}
    for r in rows:
        conv = r["conversations"] or []
        first = next((c["value"] for c in conv if c.get("from") in ("human", "user")), None)
        if not first or len(first) > 12000:
            continue
        by.setdefault(r["source"], []).append(first)
    total = a.n + a.n_eval
    srcs = sorted(by)
    share = {s: CAPS.get(s, None) for s in srcs}
    free = [s for s in srcs if share[s] is None]
    rest = 1.0 - sum(v for v in share.values() if v)
    for s in free:
        share[s] = rest / len(free)
    picked = []
    for s in srcs:
        k = min(len(by[s]), int(round(share[s] * total)))
        for txt in rnd.sample(by[s], k):
            picked.append((s, txt))
    rnd.shuffle(picked)
    ev, tr = picked[: a.n_eval], picked[a.n_eval :]
    for path, part, tag in ((a.train, tr, "t"), (a.eval, ev, "e")):
        with open(path, "w") as f:
            for i, (s, txt) in enumerate(part):
                f.write(json.dumps({"id": f"{tag}{i}", "source": s, "messages": [{"role": "user", "content": txt}]}) + "\n")
    print({s: sum(1 for x, _ in tr if x == s) for s in srcs}, len(tr), len(ev))


if __name__ == "__main__":
    main()
