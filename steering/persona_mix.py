"""Learn how much of each Big Five steering vector a reader gets: cᵢ = bᵢ + αᵢ·Zᵢ(reader).

The baseline reads the article as an "average reader". Here the reader enters through
their Big Five scores (Track 4, centred on the train readers' mean): every essay is the
article run through the frozen LLaMA with

    h_key ← h_key + Σᵢ cᵢ · Vᵢ          (all tokens, block ``key``, as repeng steers)

then the frozen baseline head (linear, layer 16, mean pooling, weight decay 10) predicts
that reader's own empathy and distress. ``Vᵢ`` are our Steer2Adapt vectors (unit norm,
``pca_center``). Trained parameters, all shared by every reader:

    shared        cᵢ = bᵢ                     one "general persona" for every reader
    person        cᵢ = αᵢ·Zᵢ                  the reader's own traits only
    both          cᵢ = bᵢ + αᵢ·Zᵢ             general persona, moved by the reader's traits
    offset        no steering; output + β₀ + β·Z   (the traits added to the *prediction*)
    offset_both   both + offset, trained together — does steering add anything on top?
    ridge_person, ridge_both
                  person / both on top of the *fixed* offset_z offset (below): only the
                  steering is trained, so the difference to offset_z isolates what steering
                  adds beyond the best plain offset

Fixed controls (no gradient training): ``base`` (the frozen baseline: one prediction per
article), ``offset_z`` (ridge of the residual on Z — the closed-form version of ``offset``)
and ``person_b`` (the reader's mean residual on the training essays, shrunk; needs the
reader in training — a reference for known readers, 0 for new ones).

Protocols:
    holdout   the baseline's split (75 train / 10 val / 14 test articles). Val readers are
              train readers (new articles); test readers are new people — their Z comes
              from goldstandard_PER.csv (34 of 57 readers, 59 of 83 essays; the rest get
              Z = 0). The epoch with the best val r is scored on test.
    cv        article-grouped K-fold over the 85 non-test train articles: per fold the head
              is refit on the training folds and every method is trained there for a fixed
              number of epochs (no selection); out-of-fold predictions of all ~860 essays
              are pooled. Readers are known, articles are new.

Metrics per label: essay-level Pearson, within-article Pearson (prediction and label both
centred on their article's mean — undefined for one prediction per article, so it
isolates the personalisation) and MAE.

    python -m steering.persona_mix --model-path ~/wassa_Luka/models/Llama-3.1-8B-Instruct --key 10
    python -m steering.persona_mix --model-path ... --key 10 --protocol cv --variants offset,person,both,offset_both
"""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from engagement.__main__ import load_config
from engagement.data import LABELS
from engagement.evaluate import _train_targets, holdout_split, pearson
from engagement.features import FeatureStore, build_prompt, cache_path
from engagement.heads import TorchHead

from . import TRAITS
from .steered import SteeredLlama

# Track 4 column per trait, in TRAITS order. The neuroticism vector's positive pole is low
# neuroticism, which is what Track 4 measures as "stability" — same sign, no flip.
TRAIT_COLS = ['personality_openess', 'personality_conscientiousness', 'personality_extraversion',
              'personality_agreeableness', 'personality_stability']
PER_FILES = {'train': 'track4_train.csv', 'test': 'test/test_data_with_labels/goldstandard_PER.csv'}
# (b, α, trained output offset)
VARIANTS = {'shared': (True, False, False), 'person': (False, True, False), 'both': (True, True, False),
            'offset': (False, False, True), 'offset_both': (True, True, True),
            'ridge_person': (False, True, False), 'ridge_both': (True, True, False)}
# on top of the *fixed* closed-form offset of the offset_z control: only the steering is
# trained, so the difference to offset_z is exactly what steering adds beyond that offset
ON_RIDGE = {'ridge_person', 'ridge_both'}
HEAD_LAYER = 16


def person_id(split: str, p) -> str:
    """Same id as ``engagement.data.build`` gives the essays' ``person`` column."""
    return f'{split}:{str(p).lstrip("p").lstrip("0") or "0"}'


def load_z(raw_dir: Path, train_persons) -> tuple[pd.DataFrame, pd.Series]:
    """Big Five per person, centred on the mean of the train readers."""
    frames = []
    for split, f in PER_FILES.items():
        df = pd.read_csv(raw_dir / f)
        df.index = [person_id(split, p) for p in df.person_id]
        frames.append(df[TRAIT_COLS].astype(float))
    Z = pd.concat(frames)
    Z = Z[~Z.index.duplicated()]
    mean = Z.loc[Z.index.intersection(list(train_persons))].mean()
    return (Z - mean).rename(columns=dict(zip(TRAIT_COLS, TRAITS))), mean


def metrics(df: pd.DataFrame, pred: np.ndarray) -> dict:
    out, g = {}, df.article_key.to_numpy()
    for j, lab in enumerate(LABELS):
        y, p = df[lab].to_numpy(float), pred[:, j]
        yc = y - pd.Series(y).groupby(g).transform('mean').to_numpy()
        pc = p - pd.Series(p).groupby(g).transform('mean').to_numpy()
        out[lab] = {'r': pearson(p, y),
                    'r_within': pearson(pc, yc) if pc.std() > 1e-6 else float('nan'),
                    'mae': float(np.abs(p - y).mean())}
    out['r_avg'] = float(np.mean([out[l]['r'] for l in LABELS]))
    return out


def ridge_fit(X, y, lam=1.0):
    X = np.c_[np.ones(len(X)), X]
    R = lam * np.eye(X.shape[1]); R[0, 0] = 0  # no shrinkage on the intercept
    return np.linalg.solve(X.T @ X + R, X.T @ y)


def fit_head(cfg, store, essays):
    """The fixed baseline line, fit on these essays' articles (adjusted target)."""
    T, _ = _train_targets(essays, cfg['targets']['kind'], cfg['targets']['person_ridge'])
    h = cfg['head']
    head = TorchHead(10.0, 0, h['dropout'], h['lr'], h['epochs'], cfg['seed'])
    head.fit(store.X(list(T.index), HEAD_LAYER, 'mean'), T[LABELS].to_numpy())
    return head.net.eval().requires_grad_(False).to('cuda')


class Mixer:
    """Frozen LLaMA + a frozen head, steered at ``key``; caches the unsteered prediction."""

    def __init__(self, llm: SteeredLlama, head, V: torch.Tensor, key: int, prefixes: dict, ckpt: bool):
        self.llm, self.head, self.V, self.key, self.pre, self.ckpt = llm, head, V, key, prefixes, ckpt
        self._base = {}

    def steer(self, art: str, c: torch.Tensor) -> torch.Tensor:
        """``c`` [n, 5] -> [n, 2] predictions."""
        H = self.pre[art].to(self.llm.device, non_blocking=True)
        hs = self.llm.suffix(H.expand(len(c), -1, -1), self.key, HEAD_LAYER, c @ self.V, self.ckpt)
        return self.head(hs.float().mean(1))

    @torch.no_grad()
    def base(self, art: str) -> torch.Tensor:
        """[1, 2] unsteered prediction."""
        if art not in self._base:
            H = self.pre[art].to(self.llm.device, non_blocking=True)
            self._base[art] = self.head(self.llm.suffix(H, self.key, HEAD_LAYER).float().mean(1))
        return self._base[art]


class Params:
    def __init__(self, name, dev):
        self.use_b, self.use_a, self.use_w = VARIANTS[name]
        self.b = torch.zeros(5, device=dev, requires_grad=self.use_b)
        self.a = torch.zeros(5, device=dev, requires_grad=self.use_a)
        self.w = torch.zeros(6, 2, device=dev, requires_grad=self.use_w)  # [1, Z] -> offset
        self.w0 = None  # fixed offset (ON_RIDGE variants), not trained

    def trained(self):
        return [p for p, u in ((self.b, self.use_b), (self.a, self.use_a), (self.w, self.use_w)) if u]

    def snapshot(self):
        return {'b': self.b.tolist(), 'alpha': self.a.tolist(), 'offset': self.w.tolist()}

    def clone(self):
        c = object.__new__(Params)
        c.use_b, c.use_a, c.use_w = self.use_b, self.use_a, self.use_w
        c.b, c.a, c.w = self.b.detach().clone(), self.a.detach().clone(), self.w.detach().clone()
        c.w0 = self.w0
        return c


def forward(mixer: Mixer, art: str, Z: torch.Tensor, P: Params) -> torch.Tensor:
    """[n, 5] reader traits -> [n, 2] predictions for the readers of ``art``."""
    n = len(Z)
    if P.use_a:
        p = mixer.steer(art, P.a * Z + (P.b if P.use_b else 0))
    elif P.use_b:  # every reader gets the same steering: run the article once
        p = mixer.steer(art, P.b[None]).expand(n, -1)
    else:
        p = mixer.base(art).expand(n, -1)
    if P.use_w or P.w0 is not None:
        Zx = torch.cat([torch.ones(n, 1, device=Z.device), Z], 1)
        p = p + Zx @ (P.w if P.use_w else P.w0)
    return p


@torch.no_grad()
def predict(mixer, groups, df, P) -> np.ndarray:
    """Predictions in the row order of ``df``; ``groups[art] = (Z, Y, rows)``."""
    out = {}
    for art, (Z, _, rows) in groups.items():
        out.update(zip(rows, forward(mixer, art, Z, P).float().cpu().numpy()))
    return np.stack([out[i] for i in df.index])


def train(name, mixer, groups, y_sd, args, log, val=None, w0=None):
    """Adam on the variant's parameters, one step per article. ``val = (df, groups)`` keeps
    the epoch with the best val r; without it the last epoch is returned. ``w0``: the fixed
    ridge offset, used by the ON_RIDGE variants."""
    P = Params(name, mixer.llm.device)
    if name in ON_RIDGE:
        P.w0 = torch.tensor(w0, dtype=torch.float32, device=mixer.llm.device)
    opt = torch.optim.Adam(P.trained(), lr=args.lr)
    rng = np.random.default_rng(args.seed)
    arts, hist, best = list(groups), [], None
    for ep in range(1, args.epochs + 1):
        t0, loss_sum = time.time(), 0.0
        for art in rng.permutation(arts):
            Z, Y = groups[art][:2]
            opt.zero_grad()
            step = args.chunk if P.use_a else len(Z)  # without α the article runs once
            for s in range(0, len(Z), step):  # gradient accumulation over readers
                p = forward(mixer, art, Z[s:s + step], P)
                loss = (((p - Y[s:s + step]) / y_sd) ** 2).mean() * len(p) / len(Z)
                loss.backward()
                loss_sum += loss.item()
            opt.step()
        row = {'epoch': ep, 'train_loss': loss_sum / len(arts), **P.snapshot(), 'seconds': round(time.time() - t0, 1)}
        msg = f'  [{name}] epoch {ep}: loss {row["train_loss"]:.4f}'
        if val is not None:
            m = metrics(val[0], predict(mixer, val[1], val[0], P))
            row['val'] = m
            msg += (f'  val r emp {m["empathy"]["r"]:.3f} dis {m["distress"]["r"]:.3f} '
                    f'(within {m["empathy"]["r_within"]:.3f} / {m["distress"]["r_within"]:.3f})')
            if best is None or m['r_avg'] > best[0]['val']['r_avg']:
                best = (row, P.clone())
        log(f'{msg}  b {np.round(row["b"], 2).tolist()} α {np.round(row["alpha"], 2).tolist()}  {row["seconds"]}s')
        hist.append(row)
    return (best if best else (row, P.clone())), hist


def controls(mixer, groups_tr, tr, Zdf, lam):
    """Fixed controls fit on ``tr``: ({name: fn(groups, df) -> pred}, ridge offset W [6, 2])."""
    zero = Params('offset', mixer.llm.device)  # w = 0: the unsteered baseline
    base = lambda g, df: predict(mixer, g, df, zero)
    Zof = lambda df: Zdf.reindex(df.person).fillna(0.0).to_numpy()
    res_tr = tr[LABELS].to_numpy(float) - base(groups_tr, tr)
    W = ridge_fit(Zof(tr), res_tr, lam=1.0)
    resid = pd.DataFrame(res_tr, index=tr.person.to_numpy(), columns=LABELS)
    g = resid.groupby(level=0)
    pb = g.sum() / (g.size().to_numpy()[:, None] + lam)
    return {'base': base,
            'offset_z': lambda gr, df: base(gr, df) + np.c_[np.ones(len(df)), Zof(df)] @ W,
            'person_b': lambda gr, df: base(gr, df) + pb.reindex(df.person).fillna(0.0).to_numpy()}, W


def table(log, title, cols, rows):
    """rows: [(name, {col: metrics})]"""
    f = lambda m, l: (f'{m[l]["r"]:.3f} ({m[l]["r_within"]:+.2f})').replace('(+nan)', '(  —  )').replace('(nan)', '(  —  )')
    log(f'\n== {title}: essay-level r (within-article r)')
    log(f'{"":12s} | ' + ' | '.join(f'{c + " emp":>14s} {c + " dis":>14s}' for c in cols))
    for name, r in rows:
        log(f'{name:12s} | ' + ' | '.join(f'{f(r[c], "empathy"):>14s} {f(r[c], "distress"):>14s}' for c in cols))


def main():
    ap = argparse.ArgumentParser(description=__doc__.split('\n')[0])
    ap.add_argument('--config', default='configs/baseline.yaml')
    ap.add_argument('--model-path', required=True)
    ap.add_argument('--vectors', default='steering/vectors')
    ap.add_argument('--method', default='pca_center', choices=['pca_center', 'diffmean'])
    ap.add_argument('--key', type=int, default=10, help='repeng layer key to steer at (< 15)')
    ap.add_argument('--protocol', default='holdout', choices=['holdout', 'cv'])
    ap.add_argument('--folds', type=int, default=5, help='cv only')
    ap.add_argument('--variants', default='shared,person,both,offset,offset_both')
    ap.add_argument('--epochs', type=int, default=10)
    ap.add_argument('--lr', type=float, default=0.05)
    ap.add_argument('--chunk', type=int, default=4, help='readers per forward pass')
    ap.add_argument('--no-ckpt', action='store_true', help='no gradient checkpointing (more memory)')
    ap.add_argument('--max-train-articles', type=int, default=0, help='smoke test: use only this many')
    ap.add_argument('--seed', type=int, default=0)
    ap.add_argument('--out', default='steering/results/persona_mix')
    args = ap.parse_args()
    assert 0 <= args.key < HEAD_LAYER - 1, 'steer below the head layer'
    variants = args.variants.split(',')

    cfg = load_config(args.config)
    lam = cfg['targets']['person_ridge']
    proc = Path(cfg['data']['processed_dir'])
    essays, articles = pd.read_csv(proc / 'essays.csv'), pd.read_csv(proc / 'articles.csv')
    tr, val, test, train_all, _ = holdout_split(cfg, essays)
    if args.max_train_articles:
        keep = sorted(train_all.article_key.unique())[:args.max_train_articles]
        tr, train_all = tr[tr.article_key.isin(keep)], train_all[train_all.article_key.isin(keep)]
    Zdf, z_mean = load_z(Path(cfg['data']['raw_dir']), train_all.person.unique())

    out_dir = Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)
    stem = out_dir / f'{args.protocol}_key{args.key}_{time.strftime("%Y%m%d-%H%M%S")}'
    log_lines = []

    def log(s):
        print(s, flush=True)
        log_lines.append(s)

    # ---- LLaMA, vectors, prefixes (blocks 0..key, once per article)
    store = FeatureStore(cache_path(cfg))
    llm = SteeredLlama(args.model_path)
    li = list(np.load(Path(args.vectors) / f'{TRAITS[0]}_llama_3_1_8b_ins.npz')['layers']).index(args.key)
    V = []
    for t in TRAITS:
        d = np.load(Path(args.vectors) / f'{t}_llama_3_1_8b_ins.npz')[args.method][li]
        V.append(d / np.linalg.norm(d))
    V = torch.tensor(np.stack(V), dtype=torch.float32, device=llm.device)  # [5, d]

    art_rows = articles.set_index('article_key')
    need = sorted(set(train_all.article_key) | set(test.article_key))
    prefixes, norms, sanity = {}, [], []
    t0 = time.time()
    for k in need:
        r = art_rows.loc[k]
        ids = llm.encode(build_prompt(llm.tok, r.title, r.text, cfg)[0])
        with torch.no_grad():
            H = llm.prefix(ids, args.key)
            norms.append(H[0, 1:].float().norm(dim=-1).median().item())
            if len(sanity) < 5:  # unsteered pass must reproduce the cached baseline features
                hs = llm.suffix(H, args.key, HEAD_LAYER)[0].float().mean(0)
                cached = torch.tensor(store.X([k], HEAD_LAYER, 'mean')[0], device=llm.device)
                sanity.append(torch.nn.functional.cosine_similarity(hs, cached, dim=0).item())
        prefixes[k] = H.cpu().pin_memory()
    log(f'prefixes: {len(need)} articles at key {args.key} in {time.time() - t0:.0f}s; '
        f'residual norm median {np.median(norms):.1f}; sanity cos min {min(sanity):.5f}')

    dev = llm.device

    def group(df):
        g = {}
        for art, d in df.groupby('article_key'):
            Zt = torch.tensor(Zdf.reindex(d.person).fillna(0.0).to_numpy(), dtype=torch.float32, device=dev)
            Yt = torch.tensor(d[LABELS].to_numpy(float), dtype=torch.float32, device=dev)
            g[art] = (Zt, Yt, list(d.index))
        return g

    report = {'args': vars(args), 'traits': TRAITS, 'z_columns': TRAIT_COLS, 'z_train_mean': z_mean.tolist(),
              'head': f'linear L{HEAD_LAYER} mean wd=10, refit on each training set (adjusted target)',
              'residual_norm_median': float(np.median(norms)), 'sanity_cos_min': float(min(sanity))}

    def save():
        json.dump({**report, 'log': log_lines}, open(f'{stem}.json', 'w'), indent=2)

    if args.protocol == 'holdout':
        mixer = Mixer(llm, fit_head(cfg, store, tr), V, args.key, prefixes, not args.no_ckpt)
        G = {'tr': group(tr), 'val': group(val), 'test': group(test)}
        y_sd = torch.tensor(tr[LABELS].std().to_numpy(), dtype=torch.float32, device=dev)
        has_z = test.person.isin(Zdf.index).to_numpy()

        def score(fn):
            pv, pt = fn(G['val'], val), fn(G['test'], test)
            return {'val': metrics(val, pv), 'test': metrics(test, pt), 'test_with_z': metrics(test[has_z], pt[has_z])}

        report['n'] = {'train_essays': len(tr), 'val_essays': len(val), 'test_essays': len(test),
                       'test_essays_with_z': int(has_z.sum())}
        ctrl, W = controls(mixer, G['tr'], tr, Zdf, lam)
        report['controls'] = {n: score(fn) for n, fn in ctrl.items()}
        report['variants'] = {}
        for name in variants:
            (row, P), hist = train(name, mixer, G['tr'], y_sd, args, log, val=(val, G['val']), w0=W)
            report['variants'][name] = {**score(lambda g, df: predict(mixer, g, df, P)),
                                        'best_epoch': row['epoch'], **P.snapshot(), 'history': hist}
            save()
        rows = list(report['controls'].items()) + list(report['variants'].items())
        table(log, f'holdout, key {args.key} — val: known readers, new articles; test: new readers', ['val', 'test', 'test_with_z'], rows)

    else:  # article-grouped CV over the non-test train articles
        arts = np.array(sorted(train_all.article_key.unique()))
        fold_of = dict(zip(np.random.default_rng(args.seed).permutation(arts), np.arange(len(arts)) % args.folds))
        fold = train_all.article_key.map(fold_of).to_numpy()
        oof = {n: np.full((len(train_all), 2), np.nan) for n in ['base', 'offset_z', 'person_b'] + variants}
        per_fold, params = {n: [] for n in oof}, {n: [] for n in variants}
        pos = pd.Series(np.arange(len(train_all)), index=train_all.index)
        for f in range(args.folds):
            ftr, fte = train_all[fold != f], train_all[fold == f]
            log(f'-- fold {f + 1}/{args.folds}: train {ftr.article_key.nunique()} articles / {len(ftr)} essays, '
                f'held out {fte.article_key.nunique()} / {len(fte)}')
            mixer = Mixer(llm, fit_head(cfg, store, ftr), V, args.key, prefixes, not args.no_ckpt)
            gtr, gte = group(ftr), group(fte)
            y_sd = torch.tensor(ftr[LABELS].std().to_numpy(), dtype=torch.float32, device=dev)
            fns, W = controls(mixer, gtr, ftr, Zdf, lam)
            for name in variants:
                (_, P), _ = train(name, mixer, gtr, y_sd, args, log, w0=W)
                fns[name] = lambda g, df, P=P: predict(mixer, g, df, P)
                params[name].append(P.snapshot())
            for name, fn in fns.items():
                p = fn(gte, fte)
                oof[name][pos[fte.index].to_numpy()] = p
                per_fold[name].append(metrics(fte, p))
            report['cv'] = {n: {'pooled': metrics(train_all, np.nan_to_num(oof[n])) if f == args.folds - 1 else None,
                                'per_fold': per_fold[n], 'params': params.get(n)} for n in oof}
            save()
        report['n'] = {'essays': len(train_all), 'articles': int(len(arts)), 'folds': args.folds, 'epochs': args.epochs}
        rows = [(n, {'pooled': report['cv'][n]['pooled']}) for n in oof]
        table(log, f'{args.folds}-fold article CV, key {args.key}, {len(train_all)} essays — known readers, new articles',
              ['pooled'], rows)
        log('per-fold essay r (mean ± sd over folds):')
        for n in oof:
            for lab in LABELS:
                v = [m[lab]['r'] for m in per_fold[n]]
                log(f'  {n:12s} {lab:8s} {np.mean(v):.3f} ± {np.std(v):.3f}')
        log('per-fold difference to offset_z (essay r / within-article r; folds with a gain):')
        report['vs_offset_z'] = {}
        for n in variants:
            for lab in LABELS:
                for m in ('r', 'r_within'):
                    d = [x[lab][m] - y[lab][m] for x, y in zip(per_fold[n], per_fold['offset_z'])]
                    report['vs_offset_z'].setdefault(n, {}).setdefault(lab, {})[m] = d
                    log(f'  {n:12s} {lab:8s} {m:8s} {np.mean(d):+.3f}  ({sum(v > 0 for v in d)}/{len(d)})  '
                        f'{np.round(d, 3).tolist()}')
    save()
    print(f'wrote {stem}.json')


if __name__ == '__main__':
    main()
