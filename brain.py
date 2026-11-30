"""Brain view backend (Gemma 2 and Qwen3.5): the data behind the 3D brain and the neuron zoom.

The MLP is gated:  a_j = act(g_j) * u_j,  with  g = gate_proj(n),  u = up_proj(n),  n = RMSNorm(h)   (act = GELU for Gemma, SiLU for Qwen).
The MLP output is down_proj(a). Gemma 2 then applies a post-feed-forward RMSNorm before adding it to the residual stream;
Qwen3.5 adds it directly (the code below treats that case as a post-norm gain of 1 and a scale of 1).

  neuron       one MLP unit. Its "firing" is |a_j|. The `gate` g_j (what the GELU sees) decides IF it fires, the `up` value
               u_j scales HOW MUCH and may flip the sign. The brain shows the units with the largest peak |a| per layer.
  synapse      the DIRECT contribution neuron j (layer l) makes to the gate input g of neuron m (layer l+1) through the
               residual stream. Exact algebra, because RMSNorm is a per-word scale:
                   contribution = a_j * [ (gamma_pre(l+1) * W_gate[m]) . ((1+w_post) * W_down[:, j]) ] / (rms(y_l) * rms(h_{l+1}))
               Positive = pushes the gate up (excitatory), negative = pushes it down (inhibitory). Routes that go through
               attention, or through the `up` input, are not included.
  neuron input the gate pre-activation g of one neuron, split EXACTLY into: the word embedding, every earlier attention
               block, every earlier MLP layer (and each individual neuron in it). Gemma has no biases, so "bias" is 0.
               `check_err` reports how closely the parts add up to the real g.
  axon         the neuron's direct effect on the next layer's gates, and on the output words (through the final norm and
               unembedding; the final logit soft-cap and later layers are ignored).
"""
import time

import torch
from transformers.activations import ACT2FN

from engine import jsonable

TOP_PER_SOURCE = 3
TOP_INPUTS = 8


ZERO_CENTERED = ("gemma", "qwen3_5", "qwen3_next")  # model types whose RMSNorm multiplies by (1 + weight)


class Brain:
    def __init__(self, engine, http_error, max_tokens=64):
        self.E, self.HTTPError, self.max_tokens = engine, http_error, max_tokens
        self.chat = lambda: False  # replaced by the app with a per-request flag
        self.L, self.D = engine.L, engine.D
        c = engine.tcfg
        self.F = c.intermediate_size
        self.eps = c.rms_norm_eps
        self.layers = engine.layers
        self.zero_centered = str(getattr(c, "model_type", "")).startswith(ZERO_CENTERED)
        self.act_name = getattr(c, "hidden_activation", None) or c.hidden_act
        self.act = ACT2FN[self.act_name]
        self.act_label = {"silu": "SiLU", "swish": "SiLU"}.get(self.act_name, "GELU")

    # ---------------------------------------------------------------- weights (float32 views)
    def _mat(self, lin):
        w = lin.weight
        if w.dtype in (torch.float32, torch.bfloat16, torch.float16):
            return w.float()
        import bitsandbytes as bnb  # 4-bit weights: dequantise one matrix at a time
        return bnb.functional.dequantize_4bit(w.data, w.quant_state).float()

    def Wg(self, l): return self._mat(self.layers[l].mlp.gate_proj)      # (F, D)
    def Wd(self, l): return self._mat(self.layers[l].mlp.down_proj)      # (D, F)
    def gain(self, norm):
        w = norm.weight.float()
        return 1 + w if self.zero_centered else w

    def g_pre(self, l):  # gain of the norm in front of the MLP
        m = self.layers[l]
        return self.gain(m.pre_feedforward_layernorm if hasattr(m, "pre_feedforward_layernorm") else m.post_attention_layernorm)

    def has_post(self, l): return hasattr(self.layers[l], "post_feedforward_layernorm")

    def g_post(self, l):  # gain of the norm after the MLP (Gemma 2 only; 1 otherwise)
        m = self.layers[l]
        return self.gain(m.post_feedforward_layernorm) if self.has_post(l) else torch.ones(self.D, device=self.E.device)

    def g_final(self): return self.gain(self.E.norm)

    def rms(self, x):
        return (x.pow(2).mean(-1) + self.eps).sqrt()

    # ---------------------------------------------------------------- one traced forward pass
    @torch.no_grad()
    def trace(self, ids):
        E, L = self.E, self.L
        kinds = ("hook_resid_pre", "hook_resid_mid", "hook_resid_post", "mlp.hook_pre", "mlp.hook_pre_linear", "mlp.hook_post",
                 "mlp.out.hook_out")
        want = {f"blocks.{l}.{k}" for l in range(L) for k in kinds} | {f"blocks.{l}.attn.hook_pattern" for l in E.full_layers}
        logits, cache = E.b.run_with_cache(ids[None], names_filter=lambda n: n in want)
        st = lambda k: torch.stack([cache[f"blocks.{l}.{k}"][0].float() for l in range(L)])
        pre, mid, post = st("hook_resid_pre"), st("hook_resid_mid"), st("hook_resid_post")
        T = ids.shape[0]
        pat = torch.zeros(L, E.H, T, T, device=E.device)
        for l in E.full_layers:
            pat[l] = cache[f"blocks.{l}.attn.hook_pattern"][0].float()
        tr = dict(emb=pre[0], xf=post[L - 1], mid=mid,
                  attn=mid - pre,           # what each block's token mixer added to the stream (works for linear attention too)
                  mlp=post - mid,           # what each block's MLP added to the stream
                  g=st("mlp.hook_pre"), u=st("mlp.hook_pre_linear"), a=st("mlp.hook_post"), y=st("mlp.out.hook_out"),
                  pat=pat, logits=logits[0].float())
        ry = self.rms(tr["y"])
        tr["rms_h"] = self.rms(tr["mid"])                                       # (L, T)
        tr["rms_y"] = torch.stack([ry[l] if self.has_post(l) else torch.ones_like(ry[l]) for l in range(L)])
        tr["rms_xf"] = self.rms(tr["xf"])                                       # (T,)
        return tr

    def _states(self, ids):
        _, states, _, _ = self.E.run(ids)
        return states

    def encode(self, text):
        ids = self.E.encode(str(text or "").strip(), self.max_tokens, chat=self.chat())
        if len(ids) <= 1:
            raise self.HTTPError(400, "Empty prompt.")
        return ids

    # ---------------------------------------------------------------- /api/brain
    @torch.no_grad()
    def api_brain(self, p):
        t0 = time.time()
        E, L = self.E, self.L
        ids = self.encode(p.get("prompt"))
        try:
            K = max(10, min(int(p.get("k", 90)), 120))
        except (TypeError, ValueError):
            raise self.HTTPError(400, "Bad k.")
        T = len(ids)
        tr = self.trace(ids)
        a, rh, ry = tr["a"], tr["rms_h"], tr["rms_y"]
        sl = slice(1, None) if T > 1 else slice(0, None)                        # BOS is an attention sink with odd activations
        sel = a.abs()[:, sl].amax(1).topk(K, dim=-1).indices                     # (L, K) neuron ids by peak |activity|
        A = torch.stack([a[l][:, sel[l]] for l in range(L)])                     # (L, T, K) signed

        Rm, Qm = [], []
        for l in range(L):
            Rm.append(self.g_post(l)[:, None] * self.Wd(l)[:, sel[l]])           # (D, K) what each neuron writes
            Qm.append(self.g_pre(l)[:, None] * self.Wg(l)[sel[l]].T)             # (D, K) what each gate reads
        edges, vals = [], []
        for l in range(L - 1):
            G = Rm[l].T @ Qm[l + 1]                                              # (K, K)
            den = (ry[l] * rh[l + 1])[:, None]                                   # (T, 1)
            scale = (A[l][sl].abs() / den[sl]).amax(0)                           # typical size of source activity
            top = (G.abs() * scale[:, None]).topk(TOP_PER_SOURCE, dim=1).indices  # (K, 3)
            j = torch.arange(K, device=G.device)[:, None].expand_as(top).reshape(-1)
            m = top.reshape(-1)
            v = (A[l][:, j] * G[j, m][None, :] / den).T                          # (K*3, T)
            edges += [[l + 1, int(x), int(y)] for x, y in zip(j.tolist(), m.tolist())]
            vals += v.round(decimals=3).cpu().tolist()
        inp = ((tr["emb"] @ Qm[0]) / rh[0][:, None]).T                           # (K, T) embedding -> layer-1 gates

        pred = tr["logits"].argmax(-1)                                           # (T,)
        U = E.hf.lm_head.weight[pred].float()                                    # (T, D)
        out = (A[L - 1] * ((self.g_final()[None] * U) @ Rm[L - 1]) / (ry[L - 1] * tr["rms_xf"])[:, None]).T   # (K, T)

        probs = torch.softmax(tr["logits"], -1)
        pred_out = [[E.tstr(pred[t]), float(probs[t, pred[t]])] for t in range(T)]
        att = tr["pat"].mean(1)                                                  # (L, T, T) head-averaged

        states = self._states(ids)
        ln = E.lens(states.reshape((L + 1) * T, -1), k=3)
        lp = torch.exp(ln["logits"] - ln["lse"][:, None]).cpu()
        li = ln["ids"].cpu()
        lens = [[[[E.tstr(li[l * T + t, k]), round(float(lp[l * T + t, k]), 4)] for k in range(3)] for t in range(T)] for l in range(L + 1)]

        return jsonable(dict(
            tokens=[E.tstr(i) for i in ids], n_layers=L, n_neurons=self.F, k=K, sel=sel.cpu(),
            acts=A.abs().permute(0, 2, 1).round(decimals=3),                      # (L, K, T) firing strength |a|
            edges=edges, edge_vals=vals, input=inp.round(decimals=3), output=out.round(decimals=3), pred=pred_out,
            att=att.round(decimals=3), lens=lens, layer_types=E.layer_types, act_name=self.act_label, seconds=round(time.time() - t0, 2)))

    # ---------------------------------------------------------------- /api/neuron
    @torch.no_grad()
    def api_neuron(self, p):
        t0 = time.time()
        E, L, F = self.E, self.L, self.F
        ids = self.encode(p.get("prompt"))
        try:
            l, k = int(p["layer"]), int(p["neuron"])
        except (KeyError, TypeError, ValueError):
            raise self.HTTPError(400, "Bad layer or neuron.")
        if not (1 <= l <= L and 0 <= k < F):
            raise self.HTTPError(400, f"Neuron L{l} #{k} is out of range.")
        T, li = len(ids), l - 1
        tr = self.trace(ids)
        rh, ry = tr["rms_h"], tr["rms_y"]
        z = self.g_pre(li) * self.Wg(li)[k]                                      # reading vector of this gate (D,)
        den = rh[li]                                                             # (T,)

        names = ["embedding"] + [f"attention L{i}" for i in range(1, l + 1)] + [f"MLP L{i}" for i in range(1, l)] + ["bias"]
        G = torch.zeros(T, len(names), device=z.device)
        G[:, 0] = tr["emb"] @ z / den
        for i in range(l):
            G[:, 1 + i] = tr["attn"][i] @ z / den
        best, sources = [], []
        for i in range(li):
            G[:, l + 1 + i] = tr["mlp"][i] @ z / den
            v = self.Wd(i).T @ (self.g_post(i) * z)                              # (F,) what each earlier neuron writes toward this gate
            c = tr["a"][i] * v[None, :] / (ry[i] * den)[:, None]                 # (T, F)
            vv, ii = c.abs().topk(min(TOP_INPUTS, F), dim=1)
            best.append((torch.gather(c, 1, ii), ii, i))
        check_err = float((G.sum(1) - tr["g"][li][:, k]).abs().max())
        for t in range(T):
            cand = [(float(vals[t, q]), i + 1, int(ii[t, q])) for vals, ii, i in best for q in range(vals.shape[1])]
            cand.sort(key=lambda x: -abs(x[0]))
            sources.append([[a_, b_, round(c_, 3)] for c_, a_, b_ in cand[:TOP_INPUTS]])

        wout = self.g_post(li) * self.Wd(li)[:, k]                                # what this neuron writes (D,)
        a_k = tr["a"][li][:, k]
        outgoing = [[] for _ in range(T)]
        if l < L:
            v = (self.Wg(l) @ (self.g_pre(l) * wout))                            # (F,) effect on every next-layer gate
            c = a_k[:, None] * v[None, :] / (ry[li] * rh[l])[:, None]
            top = c.abs().topk(8, dim=1).indices
            for t in range(T):
                outgoing[t] = [[l + 1, int(m), round(float(c[t, m]), 3)] for m in top[t]]

        eff = (self.g_final() * wout) @ E.hf.lm_head.weight.float().T            # (V,) direct effect on each word's logit
        pv, pi = eff.topk(10)
        sv, si = (-eff).topk(10)
        promotes = [[E.tstr(i), round(float(v), 3)] for v, i in zip(pv, pi)]
        suppresses = [[E.tstr(i), round(float(-v), 3)] for v, i in zip(sv, si)]

        g, u = tr["g"][li][:, k], tr["u"][li][:, k]
        return jsonable(dict(
            layer=l, neuron=k, tokens=[E.tstr(i) for i in ids],
            pre=g.round(decimals=3), act=a_k.abs().round(decimals=3), gate_act=self.act(g).round(decimals=3), act_name=self.act_label,
            up=u.round(decimals=3), sign=torch.sign(a_k),
            names=names, groups=G.round(decimals=3), sources=sources, outgoing=outgoing,
            promotes=promotes, suppresses=suppresses, check_err=check_err, seconds=round(time.time() - t0, 2)))
