#!/usr/bin/env python3
"""Generate drafter training data with the target itself (greedy), through a running SGLang server.
usage: gen.py PROMPTS.jsonl OUT.jsonl [--conc 64] [--max-new 1024] [--limit N]
PROMPTS.jsonl rows: {"id": ..., "messages": [{"role": "user", "content": ...}, ...]}
OUT.jsonl rows: {"id", "prompt_ids", "output_ids", "finish"}; resumable (skips ids already in OUT)."""
import argparse
import json
import os
import threading
import time
import urllib.request
from concurrent.futures import ThreadPoolExecutor

MODEL = "thinkingmachines/Inkling-2-Mini"
URL = os.environ.get("INKLING_URL", "http://127.0.0.1:8000") + "/generate"


def get_tok():
    try:
        from sglang.srt.utils.hf_transformers_utils import get_tokenizer
    except Exception:
        from sglang.srt.hf_transformers import get_tokenizer
    return get_tokenizer(MODEL, trust_remote_code=True)


def prompt_ids(tok, messages):
    ids = tok.apply_chat_template(messages, tokenize=True, add_generation_prompt=True)
    if hasattr(ids, "keys"):
        ids = ids["input_ids"]
    if ids and isinstance(ids[0], list):
        ids = ids[0]
    return [int(x) for x in ids]


def post(body, key):
    req = urllib.request.Request(URL, data=json.dumps(body).encode(),
                                 headers={"Authorization": f"Bearer {key}", "Content-Type": "application/json"})
    with urllib.request.urlopen(req, timeout=1800) as r:
        return json.loads(r.read())


def output_ids(resp):
    if "output_ids" in resp:
        return list(resp["output_ids"])
    mi = resp.get("meta_info", {})
    if "output_token_logprobs" in mi:
        return [t[1] for t in mi["output_token_logprobs"]]
    raise KeyError(f"no output ids in response keys {list(resp)} / {list(mi)}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("prompts")
    ap.add_argument("out")
    ap.add_argument("--conc", type=int, default=64)
    ap.add_argument("--max-new", type=int, default=1024)
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--temperature", type=float, default=0.0)
    a = ap.parse_args()
    key = os.environ["INKLING_API_KEY"]
    tok = get_tok()
    done = set()
    if os.path.exists(a.out):
        for line in open(a.out):
            done.add(json.loads(line)["id"])
    rows = [json.loads(l) for l in open(a.prompts)]
    rows = [r for r in rows if r["id"] not in done]
    if a.limit:
        rows = rows[: a.limit]
    lock = threading.Lock()
    fout = open(a.out, "a")
    stats = {"n": 0, "tok": 0, "t0": time.time()}

    def one(r):
        pids = prompt_ids(tok, r["messages"])
        if len(pids) > 3072:
            return
        resp = post({"input_ids": pids, "sampling_params": {"max_new_tokens": a.max_new,
                     "temperature": a.temperature}, "return_logprob": False}, key)
        oids = output_ids(resp)
        fin = resp.get("meta_info", {}).get("finish_reason")
        with lock:
            fout.write(json.dumps({"id": r["id"], "prompt_ids": pids, "output_ids": oids,
                                   "finish": fin if isinstance(fin, (str, type(None))) else fin.get("type")}) + "\n")
            fout.flush()
            stats["n"] += 1
            stats["tok"] += len(oids)
            if stats["n"] % 100 == 0:
                dt = time.time() - stats["t0"]
                print(f"{stats['n']} seqs {stats['tok']} out-tok {stats['tok'] / dt:.0f} tok/s", flush=True)

    with ThreadPoolExecutor(a.conc) as ex:
        list(ex.map(one, rows))
    dt = time.time() - stats["t0"]
    print(f"DONE {stats['n']} seqs {stats['tok']} tok in {dt:.0f}s ({stats['tok'] / max(dt, 1):.0f} tok/s)", flush=True)


if __name__ == "__main__":
    main()
