"""Statistics for concept directions (pure numpy), from the earlier MRI versions."""
import numpy as np


def loo_probe(X, y, groups):
    """Leave-one-group-out difference-of-means probe.

    X: (N, Lp, D) pooled vectors, y: (N,) in {+1, -1}, groups: (N,) ints (a pair shares a group).
    Returns held-out scores (N, Lp): projection on the unit direction learned WITHOUT the item's group,
    minus the midpoint between the class means. Score > 0 means "positive pole"."""
    scores = np.zeros((X.shape[0], X.shape[1]))
    for g in np.unique(groups):
        te = groups == g
        tr = ~te
        mp, mn = X[tr & (y > 0)].mean(0), X[tr & (y < 0)].mean(0)
        d = mp - mn
        u = d / (np.linalg.norm(d, axis=-1, keepdims=True) + 1e-12)
        mid = np.einsum("ld,ld->l", u, (mp + mn) / 2)
        scores[te] = np.einsum("nld,ld->nl", X[te], u) - mid
    return scores


def separation_metrics(scores, y):
    """Per layer: AUC, balanced accuracy at threshold 0, and Pearson r between score and label."""
    pos, neg = scores[y > 0], scores[y < 0]
    gt = (pos[:, None, :] > neg[None, :, :]).mean((0, 1))
    eq = (pos[:, None, :] == neg[None, :, :]).mean((0, 1))
    auc = gt + 0.5 * eq
    acc = 0.5 * ((pos > 0).mean(0) + (neg < 0).mean(0))
    yc = y - y.mean()
    sc = scores - scores.mean(0)
    r = (sc * yc[:, None]).sum(0) / (np.sqrt((sc ** 2).sum(0) * (yc ** 2).sum()) + 1e-12)
    return auc, acc, r
