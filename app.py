"""LLM MRI: TransformerLens 4 (TransformerBridge) + PyTorch hooks + SAELens.

  python app.py                       qwen3.5-9b (post-trained, open licence, no sign-up needed)
  MRI_MODEL=qwen3.5-2b python app.py       small enough for a 16 GB PC with no GPU (about 5 GB in bfloat16)
  MRI_MODEL=qwen3.5-9b-base python app.py
  MRI_MODEL=gemma-2-9b python app.py      (gated: needs a Hugging Face token with the Gemma licence accepted)
  MRI_MODEL=gemma-2-9b-it python app.py
  MRI_MODEL=random python app.py          tiny random Gemma-2-shaped model, random SAE (no download)
  MRI_MODEL=random-qwen python app.py     tiny random Qwen3.5-shaped model, random SAE (no download)

Routes: /api/scan /api/features /api/concept /api/steer /api/compare /api/patch /api/brain /api/neuron /api/bench/start /api/bench/stop,
plus GET /api/info /api/progress /api/bench/status.
"""
import base64
import hashlib
import json
import os
import re
import threading
import time
from collections import OrderedDict
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

import numpy as np
import torch

from concepts import CONCEPTS
from engine import Engine, jsonable
from brain import Brain
from benchmarks import BENCHES, BenchError, BenchManager
from stats import loo_probe, separation_metrics

MODEL_NAME = os.environ.get("MRI_MODEL", "qwen3.5-9b")
MAX_TOKENS = int(os.environ.get("MRI_MAX_TOKENS", "64"))
PATCH_MAX_TOKENS = int(os.environ.get("MRI_PATCH_TOKENS", "24"))
SAE_WIDTH = os.environ.get("MRI_SAE_WIDTH", "16k")  # Gemma Scope only; Qwen-Scope SAEs have one width per release
USE_SAE = os.environ.get("MRI_SAE", "1") != "0"
TOP_K = 5
STATIC = Path(__file__).parent / "static"


class HTTPError(Exception):
    def __init__(self, status, detail):
        super().__init__(detail)
        self.status, self.detail = status, detail


# ------------------------------------------------------------------ loading
PRESETS = {  # name -> (Hugging Face repo, SAELens release, SAE id pattern, Neuronpedia id pattern or None)
    "gemma-2-9b": ("google/gemma-2-9b", "gemma-scope-9b-pt-res-canonical", "layer_{l}/width_%s/canonical",
                   "gemma-2-9b/{l}-gemmascope-res-%s"),
    "gemma-2-9b-it": ("google/gemma-2-9b-it", "gemma-scope-9b-it-res-canonical", "layer_{l}/width_%s/canonical",
                      "gemma-2-9b-it/{l}-gemmascope-res-%s"),
    # Qwen-Scope SAEs were trained on the BASE model; they also read the post-trained model, with some loss (see the fidelity panel)
    "qwen3.5-9b": ("Qwen/Qwen3.5-9B", os.environ.get("MRI_SAE_RELEASE", "qwen-scope-3.5-9b-base-w64k-l50"), "layer{l}", None),
    "qwen3.5-2b": ("Qwen/Qwen3.5-2B", os.environ.get("MRI_SAE_RELEASE", "qwen-scope-3.5-2b-base-w32k-l50"), "layer{l}", None),
    "qwen3.5-2b-base": ("Qwen/Qwen3.5-2B-Base", os.environ.get("MRI_SAE_RELEASE", "qwen-scope-3.5-2b-base-w32k-l50"), "layer{l}", None),
    "qwen3.5-9b-base": ("Qwen/Qwen3.5-9B-Base", os.environ.get("MRI_SAE_RELEASE", "qwen-scope-3.5-9b-base-w64k-l50"), "layer{l}", None),
}
CTX = threading.local()  # per-request settings (the model lock means one request at a time anyway)


def load():
    if MODEL_NAME in ("random", "random-qwen"):
        from toy import make_toy, make_toy_qwen, make_toy_sae
        n = int(os.environ.get("MRI_TOY_LAYERS", "6" if MODEL_NAME == "random" else "8"))
        b, hf, _ = (make_toy if MODEL_NAME == "random" else make_toy_qwen)(layers=n)
        return Engine(b, MODEL_NAME + "-toy", sae_release="toy", sae_loader=make_toy_sae(hf.config.hidden_size, threshold=0.5 if MODEL_NAME == "random" else 0.01)), None
    from transformer_lens import TransformerBridge
    repo, rel, sid, npid = PRESETS.get(MODEL_NAME, (MODEL_NAME, None, None, None))
    dev = os.environ.get("MRI_DEVICE") or ("cuda" if torch.cuda.is_available() else "cpu")
    dtype = getattr(torch, os.environ.get("MRI_DTYPE", "bfloat16"))  # bfloat16 on CPU too: half the memory of float32
    quant = os.environ.get("MRI_QUANT", "")
    print(f"Loading {repo} on {dev} ({quant or dtype}) ... the first run downloads the weights (about 18 GB for a 9B model, 4.5 GB for 2B)", flush=True)
    kw = {}
    if quant in ("4bit", "8bit"):
        from transformers import AutoModelForCausalLM, BitsAndBytesConfig
        q = BitsAndBytesConfig(load_in_4bit=True, bnb_4bit_compute_dtype=torch.bfloat16, bnb_4bit_quant_type="nf4") \
            if quant == "4bit" else BitsAndBytesConfig(load_in_8bit=True)
        kw["hf_model"] = AutoModelForCausalLM.from_pretrained(repo, quantization_config=q, device_map="auto",
                                                              attn_implementation="eager")
    b = TransformerBridge.boot_transformers(repo, device=dev, dtype=dtype, **kw)
    if sid and "%s" in sid:
        sid = sid % SAE_WIDTH
    npid = npid % SAE_WIDTH if npid and "%s" in npid else npid
    eng = Engine(b, MODEL_NAME, sae_release=rel if (USE_SAE and rel) else None, sae_id=sid or "", neuronpedia=npid,
                 thinking=os.environ.get("MRI_THINKING", "0") == "1")
    return eng, rel


E, SAE_REL = load()
LOCK = threading.Lock()
PROGRESS = {"busy": False, "stage": "", "t0": 0.0}
L, D = E.L, E.D
BRAIN = Brain(E, HTTPError, MAX_TOKENS)
BRAIN.chat = lambda: bool(getattr(CTX, "chat", False))
BENCH = BenchManager(E, LOCK)  # runs in a background thread and takes LOCK once per question


def r(x, nd=4):
    return np.round(np.asarray(x, dtype=np.float64), nd).tolist()


def sae_layers():
    """Layers that have a Gemma Scope SAE of the chosen width."""
    if E.sae_release is None:
        return []
    if E.sae_release == "toy":
        return list(range(L))
    try:
        from sae_lens.loading.pretrained_saes_directory import get_pretrained_saes_directory
        m = get_pretrained_saes_directory()[E.sae_release].saes_map
        pat = re.compile("^" + re.escape(E.sae_id).replace(re.escape("{l}"), r"(\d+)") + "$")
        return sorted(int(x.group(1)) for x in (pat.match(k) for k in m) if x)
    except Exception:
        return list(range(L))


SAE_LAYERS = sae_layers()


def info():
    return {"model": E.name, "layers": L, "heads": E.H, "d_model": D, "device": str(E.device), "max_tokens": MAX_TOKENS,
            "patch_tokens": PATCH_MAX_TOKENS, "layer_types": E.layer_types, "chat": bool(getattr(E.tok, "chat_template", None)),
            "sae": {"release": E.sae_release, "layers": SAE_LAYERS}, "benchmarks": BENCH.catalog(),
            "concepts": [dict(id=k, name=v["name"], pos_label=v["pos_label"], neg_label=v["neg_label"], blurb=v["blurb"],
                              n_pairs=len(v["pos"]), has_words=True) for k, v in CONCEPTS.items()]}


def encode(text, label="Prompt", limit=None):
    ids = E.encode(str(text or "").strip(), limit or MAX_TOKENS, chat=bool(getattr(CTX, "chat", False)))
    if len(ids) <= 1:  # only BOS
        raise HTTPError(400, f"{label} is empty.")
    return ids


def put(cache, key, val, limit=6):
    cache[key] = val
    while len(cache) > limit:
        cache.pop(next(iter(cache)))
    return val


# ------------------------------------------------------------------ scan
def scan(p):
    ids = encode(p.get("prompt"))
    T = len(ids)
    t0 = time.time()
    PROGRESS.update(stage="forward")
    logits, states, att, _ = E.run(ids, patterns=True)
    t_fwd = time.time() - t0
    S = states.float()  # (L+1, T, D)
    norms = S.norm(dim=-1)
    deltas = (S[1:] - S[:-1]).norm(dim=-1)

    PROGRESS.update(stage="lens")
    t1 = time.time()
    final_id = int(logits[-1].argmax())
    tg = torch.full(((L + 1) * T,), -1, dtype=torch.long, device=E.device)
    for l in range(L + 1):
        tg[l * T + T - 1] = final_id
    ln = E.lens(states.reshape((L + 1) * T, D), targets=tg, k=TOP_K)
    probs = torch.exp(ln["logits"] - ln["lse"][:, None]).cpu().numpy()
    ids_np = ln["ids"].cpu().numpy()
    lens = [[[[E.tstr(ids_np[l * T + q, k]), round(float(probs[l * T + q, k]), 4)] for k in range(TOP_K)]
             for q in range(T)] for l in range(L + 1)]
    rank = [int(ln["t_rank"][l * T + T - 1]) + 1 for l in range(L + 1)]
    tprob = [float(torch.exp(ln["t_logit"][l * T + T - 1] - ln["lse"][l * T + T - 1])) for l in range(L + 1)]
    t_lens = time.time() - t1

    PROGRESS.update(stage="pca")
    flat = S.reshape(-1, D)
    flat = flat / (flat.norm(dim=1, keepdim=True) + 1e-9)
    flat = (flat - flat.mean(0, keepdim=True)).cpu().double()
    w, v = torch.linalg.eigh(flat @ flat.T)
    top = (v[:, -2:].flip(1) * w[-2:].flip(0).clamp(min=0).sqrt()).numpy()
    flow = top.reshape(L + 1, T, 2).transpose(1, 0, 2)

    a = att.float().cpu().numpy()  # (L, H, T, T)
    return {
        "model": E.name, "tokens": [E.tstr(i) for i in ids], "n_layers": L, "n_heads": E.H,
        "layer_types": E.layer_types, "window": E.window,
        "norms": r(norms.cpu(), 1), "deltas": r(deltas.cpu(), 1),
        "attention_b64": base64.b64encode(np.round(a * 255).astype(np.uint8).tobytes()).decode(),
        "attention_avg": r(a.mean(1), 3),
        "lens": lens,
        "decision": {"token": E.tstr(final_id), "rank": rank, "prob": r(tprob, 4)},
        "flow": r(flow, 4),
        "seconds": round(time.time() - t0, 2), "timing": {"forward": round(t_fwd, 2), "lens": round(t_lens, 2)},
    }


# ------------------------------------------------------------------ SAE features
def np_url(layer, feature):
    return f"https://www.neuronpedia.org/{E.neuronpedia.format(l=layer)}/{feature}" if E.neuronpedia else None


def need_sae(layer):
    if not SAE_LAYERS:
        raise HTTPError(400, "SAEs are disabled for this run (MRI_SAE=0).")
    if layer not in SAE_LAYERS:
        raise HTTPError(400, f"No SAE for layer {layer}. Available: {SAE_LAYERS[0]}..{SAE_LAYERS[-1]}.")


def features(p):
    t0 = time.time()
    ids = encode(p.get("prompt"))
    layer, n_top = int(p.get("layer", SAE_LAYERS[len(SAE_LAYERS) // 2] if SAE_LAYERS else 0)), min(int(p.get("top", 12)), 30)
    need_sae(layer)
    T = len(ids)
    _, states, _, _ = E.run(ids)
    x = states[layer + 1]  # residual stream after block `layer`, which is what Gemma Scope's residual SAEs read
    with torch.no_grad():
        sae = E.sae(layer)
        xd = x.to(sae.W_dec.dtype)
        acts = E.sae_encode(layer, x).float()  # (T, F)
        rec = sae.decode(acts.to(sae.W_dec.dtype)).float()
    xf = x.float()
    err = ((xf - rec).norm(dim=-1) ** 2 / (xf.norm(dim=-1) ** 2 + 1e-9)).cpu().numpy()
    body = acts[1:]  # skip BOS: it is an attention sink with huge, uninformative activations
    mx = body.max(0).values
    k = min(n_top, int((mx > 0).sum()))
    topf = mx.topk(k).indices.tolist() if k else []
    per_tok = []
    for q in range(T):
        a = acts[q]
        kk = min(6, int((a > 0).sum()))
        v, i = a.topk(kk) if kk else (a[:0], a[:0].long())
        per_tok.append([[int(f), round(float(s), 2)] for s, f in zip(v, i)])
    feats = []
    for f in topf:
        col = acts[:, f]
        feats.append({"id": f, "max": round(float(col[1:].max()), 2), "mean": round(float(col[1:].mean()), 2),
                      "acts": r(col, 2), "url": np_url(layer, f)})
    l0 = (acts > 0).sum(-1).cpu().numpy()
    return {"layer": layer, "d_sae": int(acts.shape[1]), "tokens": [E.tstr(i) for i in ids],
            "l0": l0.tolist(), "mean_l0": round(float(l0[1:].mean()), 1),
            "err_frac": r(err, 3), "mean_err": round(float(err[1:].mean()), 3),
            "norm": round(float(xf[1:].norm(dim=-1).mean()), 1),
            "per_token": per_tok, "top": feats, "release": E.sae_release,
            "np": E.neuronpedia.format(l=layer) if E.neuronpedia else None, "seconds": round(time.time() - t0, 2)}


# ------------------------------------------------------------------ concept directions
_FEAT, _PROBE = OrderedDict(), OrderedDict()


def concept_spec(p):
    c = p.get("concept")
    if isinstance(c, str):
        if c not in CONCEPTS:
            raise HTTPError(400, f"Unknown concept '{c}'.")
        d = CONCEPTS[c]
        spec = dict(id=c, name=d["name"], pos_label=d["pos_label"], neg_label=d["neg_label"], pos=list(d["pos"]),
                    neg=list(d["neg"]), pos_words=list(d["pos_words"]), neg_words=list(d["neg_words"]),
                    paired=len(d["pos"]) == len(d["neg"]))
    elif isinstance(c, dict):
        cl = lambda v: [str(t).strip()[:300] for t in (v or []) if str(t).strip()][:60]
        pos, neg = cl(c.get("pos")), cl(c.get("neg"))
        if len(pos) < 4 or len(neg) < 4:
            raise HTTPError(400, "A custom concept needs at least 4 examples on each side.")
        spec = dict(id="custom", name=str(c.get("name") or "Custom concept")[:60], pos_label="pole A", neg_label="pole B",
                    pos=pos, neg=neg, pos_words=[], neg_words=[], paired=False)
    else:
        raise HTTPError(400, "Missing concept.")
    spec["key"] = hashlib.sha1(json.dumps([spec["pos"], spec["neg"], E.name]).encode()).hexdigest()
    return spec


@torch.no_grad()
def concept_feats(spec):
    if spec["key"] in _FEAT:
        return _FEAT[spec["key"]]
    rows = [(t, 1, i) for i, t in enumerate(spec["pos"])] + [(t, -1, i) for i, t in enumerate(spec["neg"])]
    H, y, g, NR = [], [], [], []
    for k, (t, lab, i) in enumerate(rows):
        ids = encode(t, "Concept text", 64)
        _, st, _, _ = E.run(ids)
        h = st[:, 1:].float()  # skip BOS
        H.append(h.mean(1).cpu().numpy().astype(np.float64)), NR.append(h.norm(dim=-1).mean(1).cpu().numpy())
        y.append(lab), g.append(i if spec["paired"] else k)
    H, y, g = np.stack(H), np.array(y), np.array(g)
    mp, mn = H[y > 0].mean(0), H[y < 0].mean(0)
    diff = mp - mn
    gap = np.linalg.norm(diff, axis=-1)
    f = dict(H=H, y=y, g=g, paired=spec["paired"], diff=diff, gap=gap, norm_ref=np.stack(NR).mean(0))
    return put(_FEAT, spec["key"], f)


def concept(p):
    t0 = time.time()
    spec = concept_spec(p)
    f = concept_feats(spec)
    if spec["key"] not in _PROBE:
        auc, acc, rr = separation_metrics(loo_probe(f["H"], f["y"], f["g"]), f["y"])
        rng = np.random.default_rng(1)
        gi = np.unique(f["g"], return_inverse=True)[1]
        null = []
        for _ in range(40):
            yp = f["y"] * np.where(rng.random(gi.max() + 1) < 0.5, -1, 1)[gi] if f["paired"] else rng.permutation(f["y"])
            null.append(separation_metrics(loo_probe(f["H"], yp, f["g"]), yp)[0].max())
        best = int(np.lexsort((np.arange(len(auc)), -np.round(acc, 3), -np.round(auc, 3)))[0])
        put(_PROBE, spec["key"], dict(auc=auc, acc=acc, best=best, chance=float(np.percentile(null, 95)),
                                      rel_gap=f["gap"] / (f["norm_ref"] + 1e-12)))
    pr = _PROBE[spec["key"]]
    return jsonable(dict(concept=dict(id=spec["id"], name=spec["name"], pos_label=spec["pos_label"], neg_label=spec["neg_label"],
                                      n_pos=len(spec["pos"]), n_neg=len(spec["neg"]), paired=spec["paired"]),
                         layers=L, auc=pr["auc"], acc=pr["acc"], best_state=pr["best"], chance_auc=pr["chance"],
                         rel_gap=pr["rel_gap"], gap=f["gap"], norm_ref=f["norm_ref"], seconds=round(time.time() - t0, 2)))


# ------------------------------------------------------------------ steering
def steer(p):
    t0 = time.time()
    ids = encode(p.get("prompt"))
    try:
        layer = int(p.get("layer", 0))
        strengths = [max(-400.0, min(400.0, float(s))) for s in (p.get("strengths") or [p.get("strength", 0)])][:7]
        n_new = max(1, min(int(p.get("n_tokens", 25)), 60))
        temp = max(0.0, min(float(p.get("temperature", 0.0)), 2.0))
        seed = int(p.get("seed", 0))
    except (TypeError, ValueError):
        raise HTTPError(400, "Bad numeric parameter.")
    if not 0 <= layer < L:
        raise HTTPError(400, f"Steering layer must be between 0 and {L - 1}.")
    mode = p.get("mode", "concept")
    pos_set = neg_set = set()
    ref_norm = None
    if mode == "feature":
        need_sae(layer)
        feat = int(p.get("feature", 0))
        ablate = bool(p.get("ablate"))
        _, st, _, _ = E.run(ids)
        ref_norm = float(st[layer + 1, 1:].float().norm(dim=-1).mean())
        mk = lambda s: [E.feature_hook(layer, feat, scale=s, ablate=ablate)]
        label = f"SAE feature {feat} at layer {layer}" + (" (ablated)" if ablate else "")
        unit = "added along the feature's unit decoder direction; compare with the residual norm shown"
    else:
        spec = concept_spec(p)
        f = concept_feats(spec)
        diff = torch.tensor(f["diff"][layer + 1], dtype=torch.float32)  # state after block `layer`
        gap = float(f["gap"][layer + 1])
        ref_norm = float(f["norm_ref"][layer + 1])
        mk = lambda s: [E.add_hook(layer, s * diff)] if s else []
        label = f"{spec['name']} direction at layer {layer}"
        unit = "multiples of the average gap between the two poles; negative pushes toward the second pole"
        pos_set, neg_set = set(spec["pos_words"]), set(spec["neg_words"])

    def run(s):
        hooks = [] if s is None else mk(s)
        out, first = E.generate(ids, n_new, hooks=hooks, temperature=temp, seed=seed)
        new = out[len(ids):].tolist()
        lg = first.float()
        logp = lg - torch.logsumexp(lg, -1)
        tv, ti = torch.exp(logp).topk(8)
        text = E.tok.decode(new)
        words = re.findall(r"[a-z']+", text.lower())
        d = dict(new_ids=new, text=text, tokens=[E.tstr(i) for i in new],
                 pos_words=sum(w in pos_set for w in words), neg_words=sum(w in neg_set for w in words),
                 top=[dict(t=E.tstr(int(i)), p=float(v)) for v, i in zip(tv, ti)])
        return d, logp

    base, lp_b = run(None)
    runs = []
    for s in strengths:
        rr, lp = run(s)
        a, b = base["new_ids"], rr["new_ids"]
        pb = torch.exp(lp_b)
        rr.update(strength=s, n_diff=sum(x != y for x, y in zip(a, b)) + abs(len(a) - len(b)),
                  first_diff=next((i for i, (x, y) in enumerate(zip(a, b)) if x != y), None),
                  kl=float((pb * (lp_b - lp)).sum()), tv=float(0.5 * (pb - torch.exp(lp)).abs().sum()),
                  rel=(abs(s) * (float(f["gap"][layer + 1]) if mode != "feature" else 1.0)) / (ref_norm + 1e-9))
        runs.append(rr)
    for d in [base] + runs:
        d.pop("new_ids")
    return jsonable(dict(label=label, unit=unit, layer=layer, mode=mode, base=base, runs=runs, ref_norm=ref_norm,
                         temperature=temp, n_tokens=n_new, seconds=round(time.time() - t0, 2)))


# ------------------------------------------------------------------ compare + patch
@torch.no_grad()
def last_logits_all(states):
    """Logit lens at the last position for every layer state: (L+1, V) float32 (a few hundred MB at most)."""
    W = E.hf.lm_head.weight
    x = E.norm(states[:, -1].to(W.dtype))
    lg = (x @ W.T).float()
    return torch.tanh(lg / E.cap) * E.cap if E.cap else lg


def compare(p):
    ia, ib = encode(p.get("a"), "Prompt A"), encode(p.get("b"), "Prompt B")
    la, sa, aa, _ = E.run(ia, patterns=True)
    lb, sb, ab, _ = E.run(ib, patterns=True)
    lens_a, lens_b = last_logits_all(sa), last_logits_all(sb)
    ans_a, ans_b = int(la[-1].argmax()), int(lb[-1].argmax())

    def top(lens):
        pr = torch.softmax(lens, -1)
        v, i = pr.topk(5, dim=-1)
        return [[[E.tstr(i[l, k]), round(float(v[l, k]), 4)] for k in range(5)] for l in range(L + 1)]

    pa, pb = torch.softmax(lens_a, -1), torch.softmax(lens_b, -1)

    def dist(x, y):
        x, y = x.float(), y.float()
        nx, ny = x.norm(dim=-1), y.norm(dim=-1)
        return (x - y).norm(dim=-1) / (0.5 * (nx + ny) + 1e-9), (x * y).sum(-1) / (nx * ny).clamp(min=1e-8)

    rel_last, cos_last = dist(sa[:, -1], sb[:, -1])
    out = {"tokens_a": [E.tstr(i) for i in ia], "tokens_b": [E.tstr(i) for i in ib], "n_layers": L,
           "same_length": len(ia) == len(ib),
           "norms_a": r(sa.float().norm(dim=-1).cpu(), 1), "norms_b": r(sb.float().norm(dim=-1).cpu(), 1),
           "answer_a": E.tstr(ans_a), "answer_b": E.tstr(ans_b), "lens_a": top(lens_a), "lens_b": top(lens_b),
           "ld_a": r((lens_a[:, ans_a] - lens_a[:, ans_b]).cpu(), 3), "ld_b": r((lens_b[:, ans_a] - lens_b[:, ans_b]).cpu(), 3),
           "prob_a_in_a": r(pa[:, ans_a].cpu()), "prob_a_in_b": r(pb[:, ans_a].cpu()),
           "prob_b_in_a": r(pa[:, ans_b].cpu()), "prob_b_in_b": r(pb[:, ans_b].cpu()),
           "rel_last": r(rel_last.cpu()), "cos_last": r(cos_last.cpu()),
           "att_last_a": r(aa[:, :, -1, :].float().mean(1).cpu(), 3), "att_last_b": r(ab[:, :, -1, :].float().mean(1).cpu(), 3)}
    if len(ia) == len(ib):
        rel, cos = dist(sa, sb)
        out["rel"], out["cos"] = r(rel.cpu()), r(cos.cpu())
        out["differs"] = [bool(x != y) for x, y in zip(ia.tolist(), ib.tolist())]
    return out


def patch(p):
    ic, ix = encode(p.get("clean"), "Clean prompt", PATCH_MAX_TOKENS), encode(p.get("corrupted"), "Corrupted prompt", PATCH_MAX_TOKENS)
    if len(ic) != len(ix):
        raise HTTPError(400, (f"Activation patching needs prompts with the same number of tokens. The clean prompt has {len(ic)} "
                              f"({' | '.join(E.tstr(i) for i in ic)}) and the corrupted one has {len(ix)} "
                              f"({' | '.join(E.tstr(i) for i in ix)}). Swap a word for another single-token word."))
    T = len(ic)
    if ic.tolist() == ix.tolist():
        raise HTTPError(400, "The two prompts are identical, so there is nothing to patch.")
    lc, sc, _, _ = E.run(ic)
    lx, sx, _, _ = E.run(ix)
    auto_c, auto_w = not str(p.get("correct", "")).strip(), not str(p.get("wrong", "")).strip()
    cor = int(lc[-1].argmax()) if auto_c else E.word_id(p["correct"])
    wro = int(lx[-1].argmax()) if auto_w else E.word_id(p["wrong"])
    if cor is None or wro is None:
        raise HTTPError(400, "An answer word is not a single token in this model. Try a shorter or more common word.")
    if cor == wro:
        raise HTTPError(400, f'Both prompts give the same answer ("{E.tstr(cor)}"). Pick prompts whose answers differ, '
                             "or type the two answer words yourself.")
    mc, mx = float(lc[-1][cor] - lc[-1][wro]), float(lx[-1][cor] - lx[-1][wro])
    gap = mc - mx
    if abs(gap) < 1e-3:
        raise HTTPError(400, "The model barely prefers the correct answer over the wrong one on the clean prompt compared with "
                             "the corrupted one, so the scores would be meaningless. Choose a pair whose answers clearly differ.")
    first = next(i for i in range(T) if ic[i] != ix[i])

    def metric(ids, layer, pos, vec):
        lg = E.logits_with(ids, [E.patch_hook(layer, pos, vec)])
        return float(lg[cor] - lg[wro])

    restore, brk = np.zeros((L, T)), np.zeros((L, T))
    for l in range(L):
        for pos in range(first, T):
            restore[l, pos] = (metric(ix, l, pos, sc[l, pos]) - mx) / gap
            brk[l, pos] = (mc - metric(ic, l, pos, sx[l, pos])) / gap
    pc, px = torch.softmax(lc[-1].float(), -1), torch.softmax(lx[-1].float(), -1)
    return {"tokens_clean": [E.tstr(i) for i in ic], "tokens_corrupted": [E.tstr(i) for i in ix],
            "differs": [bool(a != b) for a, b in zip(ic.tolist(), ix.tolist())], "first_diff": first, "n_layers": L,
            "correct": E.tstr(cor), "wrong": E.tstr(wro), "auto": {"correct": auto_c, "wrong": auto_w},
            "clean": {"gap": r(mc, 3), "p_correct": r(float(pc[cor])), "p_wrong": r(float(pc[wro])), "top": E.tstr(lc[-1].argmax())},
            "corrupted": {"gap": r(mx, 3), "p_correct": r(float(px[cor])), "p_wrong": r(float(px[wro])), "top": E.tstr(lx[-1].argmax())},
            "restore": r(restore, 3), "break": r(brk, 3)}


# ------------------------------------------------------------------ server
STATIC_TYPES = {".html": "text/html; charset=utf-8", ".js": "text/javascript; charset=utf-8", ".css": "text/css; charset=utf-8"}
# ------------------------------------------------------------------ benchmarking
def bench_hooks(h):
    """The optional internal change to run the benchmarks under: a concept direction or an SAE feature at one layer."""
    h = h or {}
    mode = h.get("mode", "none")
    if mode == "none":
        return [], None
    try:
        layer = int(h.get("layer", 0))
        s = max(-400.0, min(400.0, float(h.get("strength", 1.0))))
    except (TypeError, ValueError):
        raise HTTPError(400, "Bad numeric parameter.")
    if not 0 <= layer < L:
        raise HTTPError(400, f"The layer must be between 0 and {L - 1}.")
    if mode == "feature":
        need_sae(layer)
        feat, ablate = int(h.get("feature", 0)), bool(h.get("ablate"))
        if not ablate and s == 0:
            return [], None
        return [E.feature_hook(layer, feat, scale=0.0 if ablate else s, ablate=ablate)], \
            f"SAE feature {feat} at block {layer}, " + ("removed" if ablate else f"added with strength {s:g}")
    if mode == "concept":
        if s == 0:
            return [], None
        spec = concept_spec(h)
        f = concept_feats(spec)
        diff = torch.tensor(f["diff"][layer + 1], dtype=torch.float32)
        return [E.add_hook(layer, s * diff)], f"{spec['name']} direction at block {layer}, strength {s:g}"
    raise HTTPError(400, "Unknown change type.")


def bench_start(p):
    try:
        benches = [dict(id=str(b["id"]), n=max(1, min(int(b.get("n", 50)), 1000))) for b in (p.get("benches") or [])]
        cfg = dict(benches=benches, seed=int(p.get("seed", 0)), chat=bool(p.get("chat")), baseline=bool(p.get("baseline", True)),
                   gen_tokens=max(8, min(int(p.get("gen_tokens", 160)), 400)))
    except (TypeError, ValueError, KeyError):
        raise HTTPError(400, "Bad benchmark settings.")
    hooks, label = bench_hooks(p.get("hook"))
    try:
        BENCH.start(cfg, hooks, label)
    except BenchError as e:
        raise HTTPError(409, str(e))
    return {"ok": True, "hook": label}


def bench_stop(p):
    BENCH.stop()
    return {"ok": True}


ROUTES = {"/api/bench/start": bench_start, "/api/bench/stop": bench_stop, "/api/scan": scan, "/api/features": features, "/api/concept": concept, "/api/steer": steer,
          "/api/compare": compare, "/api/patch": patch,
          "/api/brain": BRAIN.api_brain, "/api/neuron": BRAIN.api_neuron}


class Handler(BaseHTTPRequestHandler):
    def _send(self, status, body, ctype="application/json"):
        data = body if isinstance(body, bytes) else json.dumps(body).encode()
        self.send_response(status)
        self.send_header("Content-Type", ctype)
        self.send_header("Content-Length", str(len(data)))
        self.end_headers()
        self.wfile.write(data)

    def do_GET(self):
        path = self.path.split("?")[0]
        if path in ("/", "/index.html"):
            self._send(200, (STATIC / "index.html").read_bytes(), "text/html; charset=utf-8")
        elif path == "/api/info":
            self._send(200, info())
        elif path == "/api/bench/status":
            self._send(200, jsonable(BENCH.status(rows="rows=1" in self.path)))
        elif path == "/api/progress":
            self._send(200, {**PROGRESS, "elapsed": round(time.time() - PROGRESS["t0"], 1) if PROGRESS["busy"] else 0})
        elif path.startswith("/static/"):
            f = (STATIC / path[len("/static/"):]).resolve()
            if STATIC.resolve() in f.parents and f.is_file() and f.suffix in STATIC_TYPES:
                self._send(200, f.read_bytes(), STATIC_TYPES[f.suffix])
            else:
                self._send(404, {"detail": "Not found"})
        else:
            self._send(404, {"detail": "Not found"})

    def do_POST(self):
        route = ROUTES.get(self.path.split("?")[0])
        if route is None:
            return self._send(404, {"detail": "Not found"})
        try:
            length = int(self.headers.get("Content-Length", 0))
            payload = json.loads(self.rfile.read(length) or b"{}")
            if route is bench_stop:  # must not wait for the model: a benchmark question may be running
                return self._send(200, route(payload))
            with LOCK:
                CTX.chat = bool(payload.get("chat"))
                PROGRESS.update(busy=True, t0=time.time(), stage="working")
                try:
                    self._send(200, jsonable(route(payload)) if route is bench_start else route(payload))
                finally:
                    PROGRESS["busy"] = False
        except HTTPError as e:
            self._send(e.status, {"detail": e.detail})
        except Exception as e:
            self._send(500, {"detail": f"{type(e).__name__}: {e}"})

    def log_message(self, fmt, *args):
        pass


if __name__ == "__main__":
    port = int(os.environ.get("PORT", "8000"))
    host = os.environ.get("HOST", "127.0.0.1")
    print(f"LLM MRI ready on http://{host}:{port}  (model: {E.name}, {E.device})", flush=True)
    ThreadingHTTPServer((host, port), Handler).serve_forever()
