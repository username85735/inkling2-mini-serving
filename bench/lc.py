#!/usr/bin/env python3
"""Long-context TTFT + decode benchmark against the running server (streaming /generate).
usage: DRAFTER_DATA=train_gen.jsonl lc.py OUT.json
Docs are real model text (train_gen outputs, decoded) cut to N tokens, wrapped in a chat prompt.
cold  = unique doc per request (random offset, no prefix reuse)
cached = same doc as a previous request, new question at the end (agent-style follow-up turn)
"""
import json, os, random, sys, threading, time, urllib.request
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "drafter"))
import gen  # noqa: E402

KEY = os.environ["INKLING_API_KEY"]
OUT = sys.argv[1]
tok = gen.get_tok()
pool = []
for l in open(os.environ["DRAFTER_DATA"]):
    pool.extend(json.loads(l)["output_ids"])
    if len(pool) > 3_000_000:
        break
rnd = random.Random(0)


def doc(n):
    s = rnd.randrange(0, len(pool) - n - 1)
    return tok.decode(pool[s:s + n])


def ids_for(text, q):
    return gen.prompt_ids(tok, [{"role": "user", "content": text + "\n\n" + q}])


def run(ids, max_new=256):
    body = json.dumps({"input_ids": ids, "stream": True,
                       "sampling_params": {"max_new_tokens": max_new, "temperature": 0}}).encode()
    req = urllib.request.Request(gen.URL, data=body,
                                 headers={"Authorization": f"Bearer {KEY}", "Content-Type": "application/json"})
    t0 = time.time(); tf = tl = None; n = 0; cached = None
    try:
        with urllib.request.urlopen(req, timeout=900) as r:
            for line in r:
                line = line.strip()
                if not line.startswith(b"data:") or line == b"data: [DONE]":
                    continue
                d = json.loads(line[5:])
                m = d.get("meta_info") or {}
                n = m.get("completion_tokens", n); cached = m.get("cached_tokens", cached)
                if n and n > 0:
                    now = time.time(); tf = tf or now; tl = now
    except Exception as e:
        return {"error": str(e)[:200], "in": len(ids)}
    return {"in": len(ids), "cached": cached, "ttft": round(tf - t0, 4) if tf else None, "out": n,
            "decode_tps": round((n - 1) / (tl - tf), 1) if tf and tl and tl > tf and n > 1 else None}


res = {"single": [], "conc": []}
Q1, Q2 = "Summarize the text above in three sentences.", "List five key terms from the text above."
for N, reps in ((1000, 3), (8000, 3), (32000, 2), (128000, 1)):
    for i in range(reps):
        d = doc(N)
        c = run(ids_for(d, Q1)); c.update(kind="cold", N=N); res["single"].append(c); print(c, flush=True)
        w = run(ids_for(d, Q2)); w.update(kind="cached", N=N); res["single"].append(w); print(w, flush=True)
for C in (4, 16):
    docs = [doc(8000) for _ in range(C)]
    out = [None] * C
    def go(j):
        out[j] = run(ids_for(docs[j], Q1))
    ths = [threading.Thread(target=go, args=(j,)) for j in range(C)]
    [t.start() for t in ths]; [t.join() for t in ths]
    for o in out:
        o.update(kind="cold8k", C=C)
    res["conc"].extend(out); print(C, out, flush=True)
json.dump(res, open(OUT, "w"), indent=1)
print("LC_DONE", flush=True)
