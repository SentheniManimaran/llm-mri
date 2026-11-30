"""LLM MRI engine for Gemma 2 and Qwen3.5 (TransformerLens 4 + PyTorch hooks + SAELens).

Everything the web app needs lives here, so it can be tested on a tiny random Gemma 2 without any download.

  TransformerLens  `TransformerBridge` wraps the Hugging Face model and exposes named hook points
                   (blocks.N.hook_resid_pre / hook_resid_post / hook_attn_out / hook_mlp_out, blocks.N.attn.hook_pattern ...)
  PyTorch hooks    steering, ablation and activation patching are forward hooks that edit a hook point's tensor
  SAELens          Gemma Scope sparse autoencoders (residual stream), loaded on demand, to read and edit features

Layer convention (same as the earlier MRI versions): state[l] is the residual stream ENTERING block l, state[0] = embeddings
(scaled by sqrt(d_model) for Gemma), state[L] = output of the last block BEFORE the final norm. The logit lens applies
the final norm, the unembedding and (Gemma 2 only) the final logit soft-cap to any of them.

Layer kinds: "sliding" and "global" attention (Gemma 2), "linear" (Qwen3.5's Gated DeltaNet layers, which have no attention map).
"""
import contextlib
import math
import os
from collections import OrderedDict

import numpy as np
import torch


def jsonable(o):
    if isinstance(o, dict):
        return {k: jsonable(v) for k, v in o.items()}
    if isinstance(o, (list, tuple)):
        return [jsonable(v) for v in o]
    if isinstance(o, torch.Tensor):
        return jsonable(o.detach().float().cpu().numpy())
    if isinstance(o, np.ndarray):
        return jsonable(o.tolist())
    if isinstance(o, (bool, np.bool_)):
        return bool(o)
    if isinstance(o, np.integer):
        return int(o)
    if isinstance(o, (float, np.floating)):
        v = float(o)
        return round(v, 5) if math.isfinite(v) else None
    return o


class Engine:
    def __init__(self, bridge, name="gemma-2-9b", sae_release=None, sae_id="layer_{l}/width_16k/canonical", sae_loader=None,
                 neuronpedia=None, thinking=False):
        self.b = bridge
        self.hf = bridge.original_model
        self.name = name
        cfg = getattr(self.hf.config, "text_config", self.hf.config)
        self.tcfg = cfg
        self.lm = self.hf.model.language_model if hasattr(self.hf.model, "language_model") else self.hf.model
        self.layers, self.norm = self.lm.layers, self.lm.norm
        self.L, self.D, self.H = cfg.num_hidden_layers, cfg.hidden_size, cfg.num_attention_heads
        self.cap = getattr(cfg, "final_logit_softcapping", None)
        self.window = getattr(cfg, "sliding_window", None)
        kinds = {"sliding_attention": "sliding", "full_attention": "global", "linear_attention": "linear"}
        lt = getattr(cfg, "layer_types", None)
        self.layer_types = [kinds.get(t, "global") for t in lt] if lt else \
            ["sliding" if i % 2 == 0 else "global" for i in range(self.L)]  # Gemma 2 alternates, layer 0 local
        if "sliding" not in self.layer_types:
            self.window = None
        self.full_layers = [l for l, t in enumerate(self.layer_types) if t != "linear"]  # layers that have an attention map
        self.device = next(self.hf.parameters()).device
        self.dtype = next(self.hf.parameters()).dtype
        self.sae_release, self.sae_id, self.neuronpedia, self.thinking = sae_release, sae_id, neuronpedia, thinking
        self._sae_loader = sae_loader  # callable(layer) -> SAE; lets tests inject a small SAE
        self._saes = OrderedDict()
        self.tok = bridge.tokenizer
        eos = getattr(getattr(self.hf, "generation_config", None), "eos_token_id", None)
        self.stop = set(eos if isinstance(eos, (list, tuple)) else ([eos] if eos is not None else []))
        if self.tok.eos_token_id is not None:
            self.stop.add(self.tok.eos_token_id)

    # ------------------------------------------------------------------ tokens
    def encode(self, text, max_tokens, chat=False):
        """Token ids. chat=True wraps the text as a user turn in the model's chat template (needed for instruction-tuned
        models to behave like assistants). The user text is cut to max_tokens BEFORE templating so the template stays intact."""
        text = str(text)
        if chat:
            if not getattr(self.tok, "chat_template", None):
                raise ValueError("This tokenizer has no chat template.")
            body = self.tok.decode(self.tok(text, add_special_tokens=False)["input_ids"][:max_tokens])
            kw = {} if self.thinking else {"enable_thinking": False}
            s = self.tok.apply_chat_template([{"role": "user", "content": body}], tokenize=False, add_generation_prompt=True, **kw)
            ids = self.tok(s, add_special_tokens=False, return_tensors="pt")["input_ids"][0]
        else:
            ids = self.tok(text, add_special_tokens=True, return_tensors="pt")["input_ids"][0][:max_tokens]
        return ids.to(self.device)

    def tstr(self, i):
        return self.tok.decode([int(i)])

    def word_id(self, w):
        w = str(w).strip()
        for cand in (" " + w, w):
            ids = self.tok(cand, add_special_tokens=False)["input_ids"]
            if len(ids) == 1:
                return int(ids[0])
        return None

    # ------------------------------------------------------------------ plain forward passes with hooks
    def _names(self, kinds, layers=None):
        layers = range(self.L) if layers is None else layers
        return {f"blocks.{l}.{k}" for l in layers for k in kinds}

    @torch.no_grad()
    def run(self, ids, kinds=("hook_resid_pre", "hook_resid_post"), patterns=False, hooks=()):
        """Forward pass. Returns logits (T, V) and the residual states as a tensor (L+1, T, D)."""
        want = self._names(kinds) | ({f"blocks.{l}.attn.hook_pattern" for l in self.full_layers} if patterns else set())
        logits, cache = self.b.run_with_cache(ids[None], names_filter=lambda n: n in want, fwd_hooks=list(hooks)) \
            if hooks else self.b.run_with_cache(ids[None], names_filter=lambda n: n in want)
        pre = [cache[f"blocks.{l}.hook_resid_pre"][0] for l in range(self.L)] if "hook_resid_pre" in kinds else None
        post_last = cache[f"blocks.{self.L - 1}.hook_resid_post"][0] if "hook_resid_post" in kinds else None
        states = torch.stack(pre + [post_last]) if pre is not None and post_last is not None else None
        att = None
        if patterns:  # (L, H, T, T); layers without an attention map (linear attention) stay all zero
            T = ids.shape[0]
            att = torch.zeros(self.L, self.H, T, T, device=self.device, dtype=logits.dtype)
            for l in self.full_layers:
                att[l] = cache[f"blocks.{l}.attn.hook_pattern"][0]
        return logits[0], states, att, cache

    @torch.no_grad()
    def logits_with(self, ids, hooks):
        return self.b.run_with_hooks(ids[None], fwd_hooks=list(hooks))[0, -1].float()

    # ------------------------------------------------------------------ logit lens
    @torch.no_grad()
    def lens(self, states, targets=None, k=5, chunk=128):
        """states (N, D) -> top-k ids, top-k logits, logsumexp, and (optionally) target logit and rank per row."""
        W = self.hf.lm_head.weight
        N = states.shape[0]
        top_i, top_v, lse = [], [], []
        t_logit, t_rank = [], []
        for s in range(0, N, chunk):
            x = self.norm(states[s:s + chunk].to(W.dtype))
            lg = (x @ W.T).float()
            if self.cap:
                lg = torch.tanh(lg / self.cap) * self.cap
            v, i = lg.topk(k, dim=-1)
            top_i.append(i), top_v.append(v), lse.append(torch.logsumexp(lg, -1))
            if targets is not None:
                t = targets[s:s + chunk]
                ok = t >= 0
                tl = lg.gather(1, t.clamp(min=0)[:, None])[:, 0]
                t_logit.append(tl)
                t_rank.append(torch.where(ok, (lg > tl[:, None]).sum(-1), torch.full_like(tl, -1, dtype=torch.long)))
        out = dict(ids=torch.cat(top_i), logits=torch.cat(top_v), lse=torch.cat(lse))
        if targets is not None:
            out["t_logit"], out["t_rank"] = torch.cat(t_logit), torch.cat(t_rank)
        return out

    # ------------------------------------------------------------------ hooks that change the model
    def add_hook(self, layer, vec, pos=None):
        """Add `vec` (D,) to the residual stream AFTER block `layer` (every position, or only `pos`)."""
        v = vec.to(self.device, self.dtype)

        def fn(x, hook=None):
            x = x.clone()
            if pos is None:
                x += v
            else:
                x[:, pos] += v
            return x
        return (f"blocks.{layer}.hook_resid_post", fn)

    def patch_hook(self, layer, pos, vec):
        """Overwrite the state entering block `layer` at position `pos`."""
        v = vec.to(self.device, self.dtype)

        def fn(x, hook=None):
            x = x.clone()
            x[:, pos] = v
            return x
        return (f"blocks.{layer}.hook_resid_pre", fn)

    # ------------------------------------------------------------------ SAELens
    def sae(self, layer):
        if layer in self._saes:
            self._saes.move_to_end(layer)
            return self._saes[layer]
        if self._sae_loader is not None:
            s = self._sae_loader(layer)
        else:
            if not self.sae_release:
                raise RuntimeError("No SAE release configured for this model.")
            from sae_lens import SAE
            s = SAE.from_pretrained(self.sae_release, self.sae_id.format(l=layer), device=str(self.device))
        s = s.to(self.device).eval()
        self._saes[layer] = s
        while len(self._saes) > 2:
            self._saes.popitem(last=False)
        return s

    @torch.no_grad()
    def sae_encode(self, layer, x):
        s = self.sae(layer)
        return s.encode(x.to(s.W_dec.dtype if hasattr(s, "W_dec") else torch.float32))

    def feature_hook(self, layer, feature, scale=0.0, ablate=False, ref=1.0):
        """Edit one SAE feature at the residual stream after block `layer`.
        ablate: remove the feature's own contribution (act * decoder direction). scale: add scale * ref * decoder direction."""
        s = self.sae(layer)
        d = s.W_dec[feature].detach()
        d = d / d.norm().clamp(min=1e-8)  # unit direction, so strengths mean the same thing for every SAE

        def fn(x, hook=None):
            x = x.clone()
            if ablate:
                a = s.encode(x[0].to(d.dtype))[:, feature]
                x[0] -= (a[:, None] * d[None]).to(x.dtype)
            if scale:
                x[0] += (scale * ref * d).to(x.dtype)[None]
            return x
        return (f"blocks.{layer}.hook_resid_post", fn)

    # ------------------------------------------------------------------ helpers for the benchmarking tab
    @torch.no_grad()
    def logits_all(self, ids, hooks=()):
        """Logits at every position, (T, V) float32, with optional forward hooks."""
        return self.b.run_with_hooks(ids[None], fwd_hooks=list(hooks))[0].float()

    @torch.no_grad()
    def generate_fast(self, ids, n_new, hooks=()):
        """Greedy continuation. Without hooks it uses the Hugging Face generate() with a KV cache (much faster); with hooks it falls
        back to the plain loop above, because the hooks live on the TransformerLens bridge. Returns the new token ids."""
        if not hooks:
            try:
                out = self.hf.generate(ids[None], attention_mask=torch.ones_like(ids)[None], max_new_tokens=n_new, do_sample=False,
                                       eos_token_id=sorted(self.stop) or None,
                                       pad_token_id=self.tok.pad_token_id if self.tok.pad_token_id is not None else self.tok.eos_token_id)
                return out[0, len(ids):].tolist()
            except Exception:
                pass
        cur, _ = self.generate(ids, n_new, hooks=hooks)
        return cur[len(ids):].tolist()

    # ------------------------------------------------------------------ generation with hooks
    @torch.no_grad()
    def generate(self, ids, n_new, hooks=(), temperature=0.0, seed=0):
        g = torch.Generator(device="cpu").manual_seed(seed)
        cur, first = ids.clone(), None
        for _ in range(n_new):
            lg = self.logits_with(cur, hooks)
            if first is None:
                first = lg.clone()
            if temperature > 0:
                nxt = torch.multinomial(torch.softmax(lg / temperature, -1).cpu(), 1, generator=g).to(self.device)
            else:
                nxt = lg.argmax(-1, keepdim=True)
            cur = torch.cat([cur, nxt.to(cur.dtype)])
            if int(nxt) in self.stop:
                break
        return cur, first
