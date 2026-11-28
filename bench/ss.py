#!/usr/bin/env python3
"""Per-stream decode speed with real prompts (streaming chat completions).

usage: ss.py NAME CONC ROUNDS MAX_TOKENS [TEMP]
Each of CONC threads runs ROUNDS requests (cycling through PROMPTS). Per request we record
TTFT and decode tok/s = (completion_tokens - 1) / (t_last_chunk - t_first_chunk).
Writes $OUT_DIR/NAME.json (default: results/) and prints a summary.
"""
import json, os, statistics, sys, threading, time, urllib.request

NAME, CONC, ROUNDS, MAXT = sys.argv[1], int(sys.argv[2]), int(sys.argv[3]), int(sys.argv[4])
TEMP = float(sys.argv[5]) if len(sys.argv) > 5 else 0.0
KEY = os.environ["INKLING_API_KEY"]
URL = os.environ.get("INKLING_URL", "http://127.0.0.1:8000") + "/v1/chat/completions"
OUT_DIR = os.environ.get("OUT_DIR", "results")
PROMPTS = [
    "Write a Python function that parses an ISO-8601 duration string like 'P3DT4H12M' into seconds, with tests.",
    "Explain how a CPU cache hierarchy works, including L1, L2, L3, cache lines, and write-back policies.",
    "A train leaves at 3:15 pm going 72 mph; another leaves the same station at 4:00 pm going 90 mph. When does the second catch up? Show your work.",
    "Write a short story (about 400 words) about a lighthouse keeper who discovers a message in a bottle.",
    "Give me a detailed step-by-step plan to migrate a PostgreSQL database from version 12 to 16 with minimal downtime.",
    "Write a bash script that finds the 10 largest files under a directory, prints their sizes in human-readable form, and skips .git folders.",
    "Compare TCP and QUIC: handshake, head-of-line blocking, congestion control, and when to use each.",
    "Implement a thread-safe LRU cache in Rust with get and put, and explain the design choices.",
]
res, lock = [], threading.Lock()


def one(prompt):
    body = json.dumps({"model": "thinkingmachines/Inkling-2-Mini", "stream": True, "max_tokens": MAXT,
                       "temperature": TEMP, "stream_options": {"include_usage": True},
                       "messages": [{"role": "user", "content": prompt}]}).encode()
    req = urllib.request.Request(URL, data=body, headers={"Authorization": f"Bearer {KEY}", "Content-Type": "application/json"})
    t0 = time.time(); tf = tl = None; usage = None; nchunks = 0
    with urllib.request.urlopen(req, timeout=600) as r:
        for line in r:
            line = line.strip()
            if not line.startswith(b"data:") or line == b"data: [DONE]":
                continue
            d = json.loads(line[5:])
            if d.get("usage"):
                usage = d["usage"]
            ch = d.get("choices") or []
            if ch and ((ch[0].get("delta") or {}).get("content") or (ch[0].get("delta") or {}).get("reasoning_content")):
                now = time.time(); nchunks += 1
                tf = tf or now; tl = now
    n = (usage or {}).get("completion_tokens", 0)
    dec = (n - 1) / (tl - tf) if tf and tl and tl > tf and n > 1 else 0.0
    return {"ttft": (tf - t0) if tf else None, "tokens": n, "decode_tps": dec, "wall": time.time() - t0, "chunks": nchunks}


def worker(i):
    for k in range(ROUNDS):
        r = one(PROMPTS[(i + k) % len(PROMPTS)])
        with lock:
            res.append(r)


T0 = time.time()
ths = [threading.Thread(target=worker, args=(i,)) for i in range(CONC)]
[t.start() for t in ths]; [t.join() for t in ths]
wall = time.time() - T0
d = [r["decode_tps"] for r in res if r["decode_tps"] > 0]
tot = sum(r["tokens"] for r in res)
out = {"name": NAME, "conc": CONC, "n": len(res), "temp": TEMP, "max_tokens": MAXT,
       "per_stream_decode_tps_median": statistics.median(d) if d else 0,
       "per_stream_decode_tps_mean": statistics.mean(d) if d else 0,
       "per_stream_decode_tps_min": min(d) if d else 0, "per_stream_decode_tps_max": max(d) if d else 0,
       "ttft_median": statistics.median([r["ttft"] for r in res if r["ttft"]]),
       "aggregate_out_tps": tot / wall, "tokens": tot, "wall": wall, "runs": res}
os.makedirs(OUT_DIR, exist_ok=True)
json.dump(out, open(os.path.join(OUT_DIR, f"{NAME}.json"), "w"), indent=1)
print(json.dumps({k: (round(v, 1) if isinstance(v, float) else v) for k, v in out.items() if k != "runs"}))
