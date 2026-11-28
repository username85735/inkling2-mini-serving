#!/usr/bin/env python3
"""Parity: our PyTorch drafter vs SGLang's DSpark drafter on the same contexts.
Needs a server started with SGLANG_DSPARK_DEBUG_DUMP=core,reqs AND tap_hook (INKLING_TAP_DUMP) and
--disable-radix-cache. Generates a few greedy sequences one at a time (bs=1), pulls SGLang's per-step draft
tokens from /get_server_info, extracts taps for each full sequence, and compares greedy blocks.
usage: parity.py eval.jsonl [--n 6] [--max-new 384]"""
import argparse
import json
import os
import sys

import torch

sys.path.insert(0, os.path.dirname(__file__))
import train as T  # noqa: E402
from drafter import Drafter, load_mtp  # noqa: E402
from safetensors.torch import load_file  # noqa: E402


def server_records(key):
    import urllib.request
    req = urllib.request.Request(T.BASE + "/get_server_info", headers={"Authorization": f"Bearer {key}"})
    d = json.loads(urllib.request.urlopen(req, timeout=60).read())
    out = []

    def walk(x):
        if isinstance(x, dict):
            if "records" in x and isinstance(x["records"], list):
                out.extend(x["records"])
                return
            for v in x.values():
                walk(v)
        elif isinstance(x, list):
            for v in x:
                walk(v)

    walk(d["internal_states"])
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("eval")
    ap.add_argument("--n", type=int, default=6)
    ap.add_argument("--max-new", type=int, default=384)
    a = ap.parse_args()
    key = os.environ["INKLING_API_KEY"]
    dev = torch.device("cuda")
    tok = __import__("gen").get_tok()
    rows = [json.loads(l) for l in open(a.eval)][: a.n]
    seqs = {}
    for r in rows:
        pids = __import__("gen").prompt_ids(tok, r["messages"])
        resp = T.post({"input_ids": pids, "sampling_params": {"max_new_tokens": a.max_new, "temperature": 0}}, key)
        rid = resp["meta_info"]["id"]
        seqs[rid] = (pids, __import__("gen").output_ids(resp))
    recs = server_records(key)
    print(f"records {len(recs)}", flush=True)
    model = Drafter().to(dev)
    sd = load_file(os.path.join(T.SNAP, "mtp.safetensors"))
    missing, extra = load_mtp(model, sd)
    assert not missing and not extra, (missing, extra[:5])
    model.attach_target(*T.load_target_modules(dev))
    model.eval()
    coll = T.TapCollector(os.environ.get("INKLING_TAP_DIR", "/dev/shm/taps"))
    taps = {rid: T.fetch_taps(coll, p + o, key) for rid, (p, o) in seqs.items()}
    for FORCED, delta in ((False, 0), (True, 0)):
        n = first = full = tok_eq = anc_ok = 0
        for rec in recs:
            for q in rec.get("reqs") or []:
                rid = q.get("rid")
                if rid not in seqs:
                    continue
                pids, oids = seqs[rid]
                ids = pids + oids
                p = q["prefix_len"] + delta
                if p < 1 or p + 8 > len(ids):
                    continue
                ref = q["draft_tokens"][-7:]
                d = model.greedy_block(taps[rid].to(dev), torch.tensor(ids, device=dev),
                                       torch.tensor([p], device=dev),
                                       forced=torch.tensor([ref], device=dev) if FORCED else None)[0].tolist()
                n += 1
                first += d[0] == ref[0]
                full += d == ref
                tok_eq += sum(x == y for x, y in zip(d, ref))
                anc_ok += 1
        if n:
            print(f"forced={FORCED} delta={delta:+d} steps={n} first-token match {first / n:.3f} full-block {full / n:.3f} "
                  f"token match {tok_eq / (7 * n):.3f}", flush=True)
    print("PARITY_DONE", flush=True)


if __name__ == "__main__":
    main()
