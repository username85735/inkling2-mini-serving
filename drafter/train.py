#!/usr/bin/env python3
"""Fine-tune Inkling 2 Mini's DSpark drafter on target-generated data, with taps pulled live from a running
SGLang server that has tap_hook.py applied (INKLING_TAP_DUMP=<dir>, --disable-radix-cache).

usage:
  train.py --data train.jsonl --eval eval.jsonl --out runs/run1 [--epochs 2 --lr 5e-5 ...]
  train.py --eval eval.jsonl --eval-only            # offline greedy acceptance of the current weights
Checkpoints: OUT/ckpt_<step>/mtp.safetensors (drop-in replacement) + OUT/log.jsonl (loss, offline tau).
"""
import argparse
import glob
import hashlib
import json
import math
import os
import queue
import random
import threading
import time
import urllib.request

import torch
from safetensors import safe_open
from safetensors.torch import load_file, save_file

from drafter import H, NTAPS, Drafter, export_mtp, load_mtp

# Snapshot of thinkingmachines/Inkling-2-Mini: set INKLING_SNAPSHOT, or it is found in the Hugging Face cache.
SNAP = os.environ.get("INKLING_SNAPSHOT") or (glob.glob(os.path.join(
    os.environ.get("HF_HOME", os.path.expanduser("~/.cache/huggingface")),
    "hub/models--thinkingmachines--Inkling-2-Mini/snapshots/*")) or ["."])[0]
BASE = os.environ.get("INKLING_URL", "http://127.0.0.1:8000")
URL = BASE + "/generate"


def key_of(ids):
    return hashlib.sha1(torch.as_tensor(ids, dtype=torch.int64).numpy().tobytes()).hexdigest()


class TapCollector:
    """Watches the tap dump dir, splits each prefill batch into sequences (positions restart at 0) and hands
    each sequence's taps to whoever requested those exact token ids."""

    def __init__(self, tap_dir):
        self.dir, self.ready, self.cv = tap_dir, {}, threading.Condition()
        os.makedirs(tap_dir, exist_ok=True)
        for f in glob.glob(os.path.join(tap_dir, "tap_*.pt")):
            os.remove(f)
        threading.Thread(target=self._loop, daemon=True).start()

    def _loop(self):
        while True:
            files = sorted(glob.glob(os.path.join(self.dir, "tap_*.pt")), key=lambda f: int(f.rsplit("_", 1)[1][:-3]))
            if not files:
                time.sleep(0.005)
                continue
            for f in files:
                try:
                    d = torch.load(f)
                except Exception:
                    time.sleep(0.01)
                    continue
                os.remove(f)
                ids, pos, taps = d["ids"], d["pos"], d["taps"]
                starts = (pos == 0).nonzero().flatten().tolist() + [len(pos)]
                with self.cv:
                    for s, e in zip(starts[:-1], starts[1:]):
                        self.ready[key_of(ids[s:e])] = taps[s:e].view(e - s, NTAPS, H)
                    self.cv.notify_all()

    def get(self, ids, timeout=600):
        k = key_of(ids)
        with self.cv:
            ok = self.cv.wait_for(lambda: k in self.ready, timeout)
            if not ok:
                raise TimeoutError("tap dump never arrived")
            return self.ready.pop(k)


def post(body, key):
    req = urllib.request.Request(URL, data=json.dumps(body).encode(),
                                 headers={"Authorization": f"Bearer {key}", "Content-Type": "application/json"})
    with urllib.request.urlopen(req, timeout=600) as r:
        return json.loads(r.read())


def fetch_taps(coll, ids, key):
    post({"input_ids": ids, "sampling_params": {"max_new_tokens": 1, "temperature": 0}}, key)
    t = coll.get(ids)
    assert t.shape[0] == len(ids), (t.shape, len(ids))
    return t


def load_target_modules(dev):
    names = {}
    with open(os.path.join(SNAP, "model.safetensors.index.json")) as f:
        wm = json.load(f)["weight_map"]
    pick = lambda pred: [n for n in wm if pred(n)]
    emb = pick(lambda n: n == "model.llm.embed.weight")
    norm = pick(lambda n: n == "model.llm.embed_norm.weight")
    head = pick(lambda n: n == "model.llm.unembed.weight")
    assert len(emb) == 1 and len(norm) == 1 and len(head) == 1, (emb, norm, head)
    out = []
    for n in (emb[0], norm[0], head[0]):
        with safe_open(os.path.join(SNAP, wm[n]), "pt", device="cpu") as f:
            out.append(f.get_tensor(n).to(dev, torch.bfloat16))
    return out


def anchors_for(n_prompt, L, k, rnd):
    lo, hi = max(n_prompt, 1), L - 8  # need p+7 <= L-1
    if hi < lo:
        return None
    cand = list(range(lo, hi + 1))
    if len(cand) > k:
        cand = sorted(rnd.sample(cand, k))
    return torch.tensor(cand, dtype=torch.int64)


def offline_eval(model, ev, dev, chunk=1024):
    """Greedy self-fed drafts vs the greedy continuation, at every response position.
    tau_uniform: 1 + mean correct drafts over all positions (optimistic).
    tau_chain: walks blocks like serving does (next anchor = p + correct + 1), which is what online accept
    length measures. cond: per-position conditional acceptance along the chain."""
    model.eval()
    u_tot = u_n = 0
    c_tok = c_steps = 0
    hits = [0] * 8
    for ids, n_prompt, taps in ev:
        L = len(ids)
        lo, hi = max(n_prompt, 1), L - 8
        if hi < lo:
            continue
        allp = torch.arange(lo, hi + 1)
        acc = torch.empty(len(allp), dtype=torch.int64)
        t, idt = taps.to(dev), torch.tensor(ids, device=dev)
        for s in range(0, len(allp), chunk):
            acc[s : s + chunk] = model.accept_stats(t, idt, allp[s : s + chunk].to(dev)).cpu()
        u_tot += acc.sum().item()
        u_n += len(acc)
        p = lo
        while p <= hi:
            c = int(acc[p - lo])
            c_steps += 1
            c_tok += c + 1
            for k in range(min(c + 1, 8)):
                hits[k] += 1
            p += c + 1
    model.train()
    # hits[k] = steps reaching position k (k=0 all steps); cond_k = P(accept k+1 | reached k+1)
    reach = [c_steps] + [0] * 7
    accd = [0] * 7
    # recompute from hits: steps with c >= k+1 is hits[k+1]
    for k in range(7):
        accd[k] = hits[k + 1] if k + 1 < 8 else 0
    cond = []
    prev = c_steps
    for k in range(7):
        cond.append(round(accd[k] / max(prev, 1), 4))
        prev = accd[k]
    return {"tau_chain": round(c_tok / max(c_steps, 1), 4), "tau_uniform": round(1 + u_tot / max(u_n, 1), 4),
            "cond_chain": cond, "steps": c_steps}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data")
    ap.add_argument("--eval", required=True)
    ap.add_argument("--out", default="runs/run")
    ap.add_argument("--init", default=os.path.join(SNAP, "mtp.safetensors"))
    ap.add_argument("--tap-dir", default=os.environ.get("INKLING_TAP_DIR", "/dev/shm/taps"))
    ap.add_argument("--epochs", type=float, default=2.0)
    ap.add_argument("--lr", type=float, default=5e-5)
    ap.add_argument("--wd", type=float, default=0.0)
    ap.add_argument("--batch", type=int, default=8)
    ap.add_argument("--anchors", type=int, default=256)
    ap.add_argument("--warmup", type=int, default=50)
    ap.add_argument("--eval-every", type=int, default=250)
    ap.add_argument("--eval-n", type=int, default=100)
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--max-steps", type=int, default=0)
    ap.add_argument("--eval-only", action="store_true")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--kd", type=float, default=0.0)
    ap.add_argument("--moe", type=int, default=0)
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    key = os.environ["INKLING_API_KEY"]
    dev = torch.device("cuda")
    torch.manual_seed(a.seed)
    rnd = random.Random(a.seed)

    model = Drafter().to(dev)
    sd = load_file(a.init)
    prefix = ""
    missing, extra = load_mtp(model, sd, prefix)
    print(f"loaded {a.init}: prefix={prefix!r} missing={missing} extra={extra[:10]}", flush=True)
    assert not missing and not extra, "checkpoint mapping mismatch"
    if a.moe:
        from drafter import upcycle
        model = upcycle(model, a.moe)
        print(f"upcycled to target-routed MoE drafter: {a.moe} experts/layer, "
              f"{sum(p.numel() for p in model.parameters())/1e6:.0f}M params", flush=True)
    model.attach_target(*load_target_modules(dev))

    coll = TapCollector(a.tap_dir)
    ev_rows = [json.loads(l) for l in open(a.eval)][: a.eval_n]
    ev = []
    for r in ev_rows:
        ids = r["prompt_ids"] + r["output_ids"]
        ev.append((ids, len(r["prompt_ids"]), fetch_taps(coll, ids, key)))
    m = offline_eval(model, ev, dev)
    tau = m["tau_chain"]
    log = open(os.path.join(a.out, "log.jsonl"), "a")
    rec = {"step": 0, **m, "t": time.time()}
    print(rec, flush=True)
    log.write(json.dumps(rec) + "\n")
    log.flush()
    if a.eval_only:
        return

    rows = [json.loads(l) for l in open(a.data)]
    rows = [r for r in rows if len(r["output_ids"]) >= 16]
    steps_per_epoch = len(rows) // a.batch
    total = int(steps_per_epoch * a.epochs) if not a.max_steps else a.max_steps
    params = [p for p in model.parameters() if p.requires_grad]
    opt = torch.optim.AdamW(params, lr=a.lr, betas=(0.9, 0.95), weight_decay=a.wd)
    sched = torch.optim.lr_scheduler.LambdaLR(
        opt, lambda s: min(1.0, (s + 1) / a.warmup) * 0.5 * (1 + math.cos(math.pi * min(s, total) / total)))

    q = queue.Queue(maxsize=a.workers * 4)

    def producer():
        order = []
        while len(order) < total * a.batch:
            perm = list(range(len(rows)))
            rnd.shuffle(perm)
            order += perm
        order = order[: total * a.batch]

        def work(i):
            r = rows[i]
            ids = r["prompt_ids"] + r["output_ids"]
            q.put((ids, len(r["prompt_ids"]), fetch_taps(coll, ids, key)))

        from concurrent.futures import ThreadPoolExecutor
        with ThreadPoolExecutor(a.workers) as ex:
            for i in order:
                while q.qsize() > a.workers * 3:
                    time.sleep(0.01)
                ex.submit(work, i)

    threading.Thread(target=producer, daemon=True).start()
    model.train()
    t0, best = time.time(), tau
    for step in range(1, total + 1):
        loss_acc = 0.0
        for _ in range(a.batch):
            ids, n_prompt, taps = q.get()
            anc = anchors_for(n_prompt, len(ids), a.anchors, rnd)
            if anc is None:
                continue
            with torch.autocast("cuda", dtype=torch.bfloat16):
                loss = model.loss(taps.to(dev), torch.tensor(ids, device=dev), anc.to(dev), kd=a.kd) / a.batch
            loss.backward()
            loss_acc += loss.item()
        torch.nn.utils.clip_grad_norm_(params, 1.0)
        opt.step()
        sched.step()
        opt.zero_grad(set_to_none=True)
        if step % 10 == 0:
            print(f"step {step}/{total} loss {loss_acc:.4f} lr {sched.get_last_lr()[0]:.2e} "
                  f"{(time.time() - t0) / step:.2f}s/step q={q.qsize()}", flush=True)
        if step % a.eval_every == 0 or step == total:
            m = offline_eval(model, ev, dev)
            tau = m["tau_chain"]
            ck = os.path.join(a.out, f"ckpt_{step}")
            os.makedirs(ck, exist_ok=True)
            save_file(export_mtp(model, prefix), os.path.join(ck, "moe.safetensors" if a.moe else "mtp.safetensors"),
                      metadata={"format": "pt"})
            rec = {"step": step, "loss": loss_acc, **m, "t": time.time()}
            print(rec, flush=True)
            log.write(json.dumps(rec) + "\n")
            log.flush()
            best = max(best, tau)
    print("TRAIN_DONE best_tau", best, flush=True)


if __name__ == "__main__":
    main()
