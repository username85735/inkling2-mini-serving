#!/usr/bin/env python3
"""Online acceptance on held-out prompts: greedy bs=1 generation through the running server (needs
SGLANG_DSPARK_DEBUG_DUMP=core,reqs), then tau = mean(correct_drafts + 1) and per-position conditional accept.
usage: online_acc.py eval_prompts.jsonl [--n 40] [--max-new 512] [--tag NAME]"""
import argparse, json, os, sys, time, urllib.request
sys.path.insert(0, os.path.dirname(__file__))
import gen
from parity import server_records

ap = argparse.ArgumentParser()
ap.add_argument("prompts"); ap.add_argument("--n", type=int, default=40); ap.add_argument("--max-new", type=int, default=512)
ap.add_argument("--tag", default="eval")
a = ap.parse_args()
key = os.environ["INKLING_API_KEY"]
def st(body):
    req = urllib.request.Request(gen.URL.rsplit("/", 1)[0] + "/set_internal_state", data=json.dumps(body).encode(),
        headers={"Authorization": f"Bearer {key}", "Content-Type": "application/json"}); urllib.request.urlopen(req).read()
st({"server_args": {"dspark_clear_info_records": True}})
tok = gen.get_tok()
rows = [json.loads(l) for l in open(a.prompts)][: a.n]
t0, ntok = time.time(), 0
for r in rows:
    resp = gen.post({"input_ids": gen.prompt_ids(tok, r["messages"]), "sampling_params": {"max_new_tokens": a.max_new, "temperature": 0}}, key)
    ntok += len(gen.output_ids(resp))
dt = time.time() - t0
cd = [q["correct_drafts"] for rec in server_records(key) if rec.get("bs") == 1 for q in (rec.get("reqs") or [])]
cond = []
for k in range(1, 8):
    reach = sum(1 for c in cd if c >= k - 1); acc = sum(1 for c in cd if c >= k)
    cond.append(round(acc / max(reach, 1), 4))
out = {"tag": a.tag, "steps": len(cd), "tau": round(sum(c + 1 for c in cd) / max(len(cd), 1), 4), "cond": cond,
       "tok_per_s_wall": round(ntok / dt, 1), "tokens": ntok}
print(json.dumps(out), flush=True)
