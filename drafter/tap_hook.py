#!/usr/bin/env python3
"""Env-gated tap dump for drafter training: INKLING_TAP_DUMP=<dir> makes the Inkling2 target write the
DSpark context taps (visits 5/23/41 + final, as the drafter receives them) of every plain EXTEND (prefill)
batch to <dir>/tap_<n>.pt as {"ids", "pos", "taps"}. Run with --disable-radix-cache so every prefill covers
the whole sequence, and with prefill CUDA graphs off (serve_tap.sh passes --disable-prefill-cuda-graph).
usage: python3 tap_hook.py [--restore]   (SGLANG_DIR: the SGLang source tree, default /sgl-workspace/sglang)"""
import os
import shutil
import sys
from pathlib import Path

P = Path(os.environ.get("SGLANG_DIR", "/sgl-workspace/sglang")) / "python/sglang/srt/models/inkling2.py"
OLD = """        auxiliary = None
        if self.capture_aux_hidden_states:
            hidden, auxiliary = hidden
"""
NEW = """        auxiliary = None
        if self.capture_aux_hidden_states:
            hidden, auxiliary = hidden
            if _TAP_DIR and auxiliary is not None and forward_batch.forward_mode.name == "EXTEND":
                _tap_dump(input_ids, positions, auxiliary)
"""
HELPER = '''
_TAP_DIR = __import__("os").environ.get("INKLING_TAP_DUMP", "")
_TAP_N = [0]


def _tap_dump(input_ids, positions, auxiliary):
    import os as _os
    import torch as _t

    aux = auxiliary if isinstance(auxiliary, _t.Tensor) else _t.cat(list(auxiliary), -1)
    tmp = _os.path.join(_TAP_DIR, ".tmp_%d.pt" % _TAP_N[0])
    _t.save({"ids": input_ids.detach().cpu(), "pos": positions.detach().cpu(),
             "taps": aux.detach().to(_t.bfloat16).cpu()}, tmp)
    _os.replace(tmp, _os.path.join(_TAP_DIR, "tap_%d.pt" % _TAP_N[0]))
    _TAP_N[0] += 1

'''

if "--restore" in sys.argv:
    shutil.copy(str(P) + ".tap.orig", P)
    print("restored")
    raise SystemExit
s = P.read_text()
if "_TAP_DIR" in s:
    print("already applied")
    raise SystemExit
assert s.count(OLD) == 1, s.count(OLD)
shutil.copy(P, str(P) + ".tap.orig")
s = s.replace(OLD, NEW)
anchor = "\nclass "
i = s.index(anchor)
s = s[:i] + "\n" + HELPER + s[i:]
P.write_text(s)
print("tap hook applied")
