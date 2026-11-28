"""Trainable PyTorch replica of Inkling 2 Mini's DSpark drafter (SGLang Inkling2ForConditionalGenerationMTP).

Inference semantics mirrored (sglang models/inkling2_mtp.py, dflash.py, dspark.py, dspark_draft.py):
- Context: for every committed position j < anchor p, 4 target taps (visits 5, 23, 41 and the final-norm state 48)
  are mixed per draft layer i with softmax(fuse_weight[i]), RMS-normed (layer.dflare_norm), projected by
  k_proj_ctx / v_proj_ctx, k_norm_ctx + RoPE(pos j) -> the draft layer's KV for position j.
- Block: [embed_norm(embed(anchor)), mask_embed x 7] at positions p..p+7, 3 pre-norm layers (q/k RMSNorm,
  neox RoPE theta 1e6, GQA 24/8, SiLU MLP 9216), non-causal over its own block, attends to context j < p;
  local layers (0, 2) only see context within 1024 of the anchor (window anchored at block start). Final norm.
- Draft token k (k=1..7) logits = softcap30(lm_head(y_k) + lm_head(hidden_out(latent_k))), vocab >= 200058 masked.
  latent_k from a GRU-like head over [state, markov_w1[prev token], y_k, f_rnn], prev token = anchor for k=1,
  f_rnn = markov_head.dflare_norm(mix(taps at p-1, softmax(fuse_weight[-1]))).
Training: teacher-forced prev tokens, CE with position decay; eval: greedy self-fed block, prefix-match count.
"""
import math

import torch
import torch.nn as nn
import torch.nn.functional as F

H, NH, NKV, HD, INTER, RANK = 2304, 24, 8, 128, 9216, 256
V_PAD, V_REAL, SOFTCAP, THETA, WIN, EPS, NTAPS = 201024, 200058, 30.0, 1e6, 1024, 1e-6, 4


class RMSNorm(nn.Module):
    def __init__(self, d, eps=EPS):
        super().__init__()
        self.weight = nn.Parameter(torch.ones(d))
        self.eps = eps

    def forward(self, x):
        xf = x.float()
        xf = xf * torch.rsqrt(xf.pow(2).mean(-1, keepdim=True) + self.eps)
        return (xf * self.weight.float()).to(x.dtype)


def rope(x, pos):
    """neox RoPE over the full head dim. x [N, heads, HD], pos [N] int64."""
    half = HD // 2
    inv = 1.0 / (THETA ** (torch.arange(0, half, device=x.device, dtype=torch.float32) / half))
    ang = pos.float()[:, None] * inv[None]
    cos, sin = ang.cos()[:, None, :], ang.sin()[:, None, :]
    xf = x.float()
    x1, x2 = xf[..., :half], xf[..., half:]
    return torch.cat([x1 * cos - x2 * sin, x2 * cos + x1 * sin], -1).to(x.dtype)


def mix_norm(taps, alpha, norm):
    """taps [N, 4, H]; alpha [4] (already softmaxed); RMSNorm of the weighted sum (fp32 accumulate)."""
    mixed = (taps.float() * alpha.float()[None, :, None]).sum(1)
    return norm(mixed).to(taps.dtype)


class SelfAttn(nn.Module):
    def __init__(self):
        super().__init__()
        self.q_proj = nn.Linear(H, NH * HD, bias=False)
        self.k_proj = nn.Linear(H, NKV * HD, bias=False)
        self.v_proj = nn.Linear(H, NKV * HD, bias=False)
        self.o_proj = nn.Linear(NH * HD, H, bias=False)
        self.q_norm, self.k_norm = RMSNorm(HD), RMSNorm(HD)
        self.k_proj_ctx = nn.Linear(H, NKV * HD, bias=False)
        self.v_proj_ctx = nn.Linear(H, NKV * HD, bias=False)
        self.k_norm_ctx = RMSNorm(HD)


class MLP(nn.Module):
    def __init__(self):
        super().__init__()
        self.gate_proj = nn.Linear(H, INTER, bias=False)
        self.up_proj = nn.Linear(H, INTER, bias=False)
        self.down_proj = nn.Linear(INTER, H, bias=False)

    def forward(self, x):
        return self.down_proj(F.silu(self.gate_proj(x)) * self.up_proj(x))


class MoEMLP(nn.Module):
    """Target-routed mixture of drafter experts: every block is routed (top-1) by the target's own hidden state at
    the anchor (the layer's tap mix at p-1), so the drafter picks an expert from what the big model 'is thinking'.
    Forward value of the gate is 1 (straight-through) so upcycled experts keep the dense model's function."""

    def __init__(self, n):
        super().__init__()
        self.n = n
        self.experts = nn.ModuleList([MLP() for _ in range(n)])
        self.router = nn.Linear(H, n, bias=False)
        nn.init.zeros_(self.router.weight)
        self.aux = None

    def forward(self, x, rfeat):
        pr = torch.softmax(self.router(rfeat).float(), -1)  # [N, E]
        top = pr.argmax(-1)
        pt = pr.gather(1, top[:, None])[:, 0]
        gate = (pt / pt.detach()).to(x.dtype)
        out = torch.zeros_like(x)
        for e in range(self.n):
            sel = (top == e).nonzero(as_tuple=True)[0]
            if sel.numel():
                out[sel] = self.experts[e](x[sel]) * gate[sel, None]
        frac = torch.bincount(top, minlength=self.n).float() / max(top.numel(), 1)
        self.aux = self.n * (frac * pr.mean(0)).sum()
        return out


class Layer(nn.Module):
    def __init__(self, local, moe=0):
        super().__init__()
        self.local = local
        self.input_layernorm, self.post_attention_layernorm = RMSNorm(H), RMSNorm(H)
        self.self_attn, self.mlp = SelfAttn(), (MoEMLP(moe) if moe else MLP())
        self.dflare_norm = RMSNorm(H)


class MarkovHead(nn.Module):
    def __init__(self):
        super().__init__()
        self.markov_w1 = nn.Embedding(V_PAD, RANK)
        self.rnn_proj = nn.Linear(2 * RANK + 2 * H, 3 * RANK)
        self.hidden_out = nn.Linear(RANK, H)
        self.dflare_norm = RMSNorm(H)

    def step(self, state, prev, y, f_rnn):
        proj = self.rnn_proj(torch.cat([state, self.markov_w1(prev).to(state.dtype), y, f_rnn], -1))
        g, c, o = proj.float().split(RANK, -1)
        g = torch.sigmoid(g)
        state = (g * state.float() + (1 - g) * torch.tanh(c)).to(state.dtype)
        return state, torch.tanh(o).to(y.dtype)


class Drafter(nn.Module):
    def __init__(self, num_layers=3, local_layer_ids=(0, 2), block=8, moe=0):
        super().__init__()
        self.block, self.gamma, self.moe = block, block - 1, moe
        self.layers = nn.ModuleList([Layer(i in local_layer_ids, moe) for i in range(num_layers)])
        self.norm = RMSNorm(H)
        self.fuse_weight = nn.Parameter(torch.zeros(num_layers + 1, NTAPS))
        self.mask_embed = nn.Parameter(torch.zeros(H))
        self.markov_head = MarkovHead()
        # frozen target modules (filled by attach_target): embed [V_PAD, H], embed_norm [H], lm_head [V_PAD, H]
        self.register_buffer("embed_w", torch.empty(0), persistent=False)
        self.register_buffer("embed_norm_w", torch.empty(0), persistent=False)
        self.register_buffer("lm_head_w", torch.empty(0), persistent=False)

    def attach_target(self, embed_w, embed_norm_w, lm_head_w):
        self.embed_w, self.embed_norm_w, self.lm_head_w = embed_w, embed_norm_w, lm_head_w

    def embed(self, ids):
        e = F.embedding(ids, self.embed_w).float()
        e = e * torch.rsqrt(e.pow(2).mean(-1, keepdim=True) + EPS) * self.embed_norm_w.float()
        return e.to(self.embed_w.dtype)

    # ---- core block forward for one sequence ----
    def block_hidden(self, taps, anchors, ids):
        """taps [L,4,H] bf16 (positions 0..L-1); anchors [A] int64 (each >= 1); ids [L] int64.
        Returns final-normed y [A, 8, H]."""
        L, A, B = taps.shape[0], anchors.shape[0], self.block
        dev, dt = taps.device, taps.dtype
        ctx_pos = torch.arange(L, device=dev)
        blk_pos = (anchors[:, None] + torch.arange(B, device=dev)[None]).reshape(-1)
        x = self.mask_embed.to(dt)[None, None].expand(A, B, H).clone()
        x[:, 0] = self.embed(ids[anchors])
        x = x.reshape(A * B, H)
        # masks [A*B, L + A*B]: context j < p (and >= p - WIN on local layers), own block only
        qa = torch.arange(A * B, device=dev) // B
        p = anchors[qa][:, None]
        j = ctx_pos[None]
        ctx_full = j < p
        ctx_local = ctx_full & (j >= p - WIN)
        own = (torch.arange(A * B, device=dev)[None] // B) == qa[:, None]
        mask_full = torch.cat([ctx_full, own], 1)
        mask_local = torch.cat([ctx_local, own], 1)
        alphas = torch.softmax(self.fuse_weight.float(), -1)
        residual = x
        for i, layer in enumerate(self.layers):
            a = layer.self_attn
            ctx = mix_norm(taps, alphas[i], layer.dflare_norm)
            kc = a.k_norm_ctx(a.k_proj_ctx(ctx).view(L, NKV, HD))
            kc = rope(kc, ctx_pos)
            vc = a.v_proj_ctx(ctx).view(L, NKV, HD)
            hn = layer.input_layernorm(residual)
            q = a.q_norm(a.q_proj(hn).view(-1, NH, HD))
            k = a.k_norm(a.k_proj(hn).view(-1, NKV, HD))
            v = a.v_proj(hn).view(-1, NKV, HD)
            q, k = rope(q, blk_pos), rope(k, blk_pos)
            K = torch.cat([kc, k], 0).transpose(0, 1)  # [NKV, L+AB, HD]
            Vv = torch.cat([vc, v], 0).transpose(0, 1)
            Q = q.transpose(0, 1)  # [NH, AB, HD]
            m = mask_local if layer.local else mask_full
            o = F.scaled_dot_product_attention(
                Q[None], K[None], Vv[None], attn_mask=m[None, None], enable_gqa=True
            )[0]
            o = a.o_proj(o.transpose(0, 1).reshape(-1, NH * HD))
            residual = residual + o
            hn = layer.post_attention_layernorm(residual)
            if self.moe:
                rfeat = ctx[anchors - 1][:, None].expand(A, B, H).reshape(A * B, H)
                residual = residual + layer.mlp(hn, rfeat)
            else:
                residual = residual + layer.mlp(hn)
        y = self.norm(residual)
        return y.view(A, B, H)

    def f_rnn(self, taps, anchors):
        alpha = torch.softmax(self.fuse_weight.float(), -1)[-1]
        return mix_norm(taps[anchors - 1], alpha, self.markov_head.dflare_norm)

    def logits(self, z):
        lg = F.linear(z, self.lm_head_w).float()
        lg = torch.tanh(lg / SOFTCAP) * SOFTCAP
        lg[..., V_REAL:] = -float("inf")
        return lg

    def loss(self, taps, ids, anchors, decay=7.0, chunk=512, kd=0.0, aux_w=0.01):
        """Teacher-forced CE over the 7 draft positions. Labels ids[p+k]; anchors need p+7 < L.
        kd > 0 mixes in distillation on the target's full next-token distribution: the target's logits for token
        p+k come from its final-norm state at position p+k-1 (tap 3) through the shared lm_head + softcap."""
        y = self.block_hidden(taps, anchors, ids)  # [A,8,H]
        A = anchors.shape[0]
        fr = self.f_rnn(taps, anchors)
        state = y.new_zeros(A, RANK)
        prev = ids[anchors]
        zs, labels = [], []
        for k in range(1, self.block):
            state, latent = self.markov_head.step(state, prev, y[:, k], fr)
            zs.append(y[:, k] + self.markov_head.hidden_out(latent))
            lab = ids[anchors + k]
            labels.append(lab)
            prev = lab
        z = torch.stack(zs, 1).reshape(-1, H)  # [A*7, H]
        lab = torch.stack(labels, 1).reshape(-1)
        th = torch.stack([taps[anchors + k - 1, 3] for k in range(1, self.block)], 1).reshape(-1, H) if kd > 0 else None
        w = torch.exp(-(torch.arange(self.gamma, device=z.device, dtype=torch.float32)) / decay).repeat(A)
        total = z.new_zeros((), dtype=torch.float32)

        def piece(zz, ll, tt=None):
            lg = self.logits(zz)
            ce = F.cross_entropy(lg, ll, reduction="none")
            if tt is None:
                return ce
            pT = torch.softmax(self.logits(tt)[:, :V_REAL], -1)
            soft = -(pT * torch.log_softmax(lg[:, :V_REAL], -1)).sum(-1)
            return (1 - kd) * ce + kd * soft

        for s in range(0, z.shape[0], chunk):
            zc, lc, wc = z[s : s + chunk], lab[s : s + chunk], w[s : s + chunk]
            if th is None:
                ce = torch.utils.checkpoint.checkpoint(piece, zc, lc, use_reentrant=False)
            else:
                ce = torch.utils.checkpoint.checkpoint(piece, zc, lc, th[s : s + chunk], use_reentrant=False)
            total = total + (ce * wc).sum()
        out = total / w.sum()
        if self.moe:
            out = out + aux_w * sum(l.mlp.aux for l in self.layers)
        return out

    @torch.no_grad()
    def greedy_block(self, taps, ids, anchors, forced=None):
        """Self-fed greedy drafts [A, 7] (what inference proposes at temperature 0). forced [A,7]: feed these
        tokens to the Markov head instead of our own argmax (teacher-forced parity)."""
        with torch.autocast("cuda", dtype=torch.bfloat16):
            return self._greedy_block(taps, ids, anchors, forced)

    def _greedy_block(self, taps, ids, anchors, forced=None):
        y = self.block_hidden(taps, anchors, ids)
        fr = self.f_rnn(taps, anchors)
        A = anchors.shape[0]
        state = y.new_zeros(A, RANK)
        prev = ids[anchors]
        out = []
        for k in range(1, self.block):
            state, latent = self.markov_head.step(state, prev, y[:, k], fr)
            prev = self.logits(y[:, k] + self.markov_head.hidden_out(latent)).argmax(-1)
            out.append(prev)
            if forced is not None:
                prev = forced[:, k - 1]
        return torch.stack(out, 1)

    @torch.no_grad()
    def accept_stats(self, taps, ids, anchors):
        """Greedy acceptance against the sequence's own continuation: correct drafts per anchor [A]."""
        d = self.greedy_block(taps, ids, anchors)
        tgt = torch.stack([ids[anchors + k] for k in range(1, self.block)], 1)
        ok = (d == tgt).int().cumprod(1)
        return ok.sum(1)


def upcycle(dense, n, noise=0.01):
    """Dense Drafter -> target-routed MoE Drafter with n copies of each MLP (+ small noise to break symmetry)."""
    m = Drafter(moe=n).to(next(dense.parameters()).device)
    own, src = m.state_dict(), dense.state_dict()
    with torch.no_grad():
        for k, v in own.items():
            if ".mlp.experts." in k:
                i = k.split(".")[1]; e = k.split(".mlp.experts.")[1].split(".")[0]
                base = src[k.replace(f".mlp.experts.{e}.", ".mlp.")]
                v.copy_(base + noise * base.float().std() * torch.randn_like(base.float()).to(base.dtype))
            elif ".mlp.router." in k:
                v.zero_()
            elif k in src:
                v.copy_(src[k])
    return m


# ---- checkpoint name mapping (mtp.safetensors <-> this module) ----
def load_mtp(model, sd, prefix=""):
    """sd: tensors from mtp.safetensors. Accepts names with an optional common prefix."""
    own = model.state_dict()
    missing, used = [], set()
    for name in own:
        key = prefix + name
        if key not in sd:
            missing.append(name)
            continue
        own[name].copy_(sd[key].to(own[name].dtype))
        used.add(key)
    extra = sorted(set(sd) - used)
    return missing, extra


def export_mtp(model, prefix=""):
    return {prefix + k: v.detach().to(torch.bfloat16).contiguous() for k, v in model.state_dict().items()}
