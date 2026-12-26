"""[Ours] Experiment 1 bookkeeping: per-fold J&F from fsvos_propfuse.py --dump files, paired bootstrap
over queries, and the pre-registered GO / NO-GO rule for running the test set.

  python tools/vid_cs_eval.py table  <out.md> <split> <folds> name=pattern ...   (pattern has {f})
  python tools/vid_cs_eval.py decide <out.md> <folds> base=pattern cand1=pattern cand2=pattern
      -> prints the chosen candidate name, or NOGO

Rule (fixed before seeing any val result): pick the candidate with the best mean val J&F;
GO if it beats the baseline by >= +0.5 J&F on the mean AND on at least 2 of the 3 val folds.
"""
import json, sys
import numpy as np


def load(pattern, folds):
    out = {}
    for f in folds:
        d = json.load(open(pattern.format(f=f)))
        out[f] = d[next(iter(d))]          # the single w
    return out


def fold_jf(q):
    cls = {}
    for r in q.values():
        c = cls.setdefault(r['cls'], [0.0, 0.0, 0])
        c[0] += r['J']; c[1] += r['F']; c[2] += r['n']
    J = np.mean([100 * v[0] / v[2] for v in cls.values()]); F = np.mean([100 * v[1] / v[2] for v in cls.values()])
    return J, F, (J + F) / 2


def boot(base, cand, folds, n=2000, seed=0):
    """Paired bootstrap over queries (resampled within each fold), mean over folds of the J&F difference."""
    rng = np.random.default_rng(seed)
    keys = {f: sorted(base[f]) for f in folds}
    diffs = []
    for _ in range(n):
        d = []
        for f in folds:
            ks = [keys[f][i] for i in rng.integers(0, len(keys[f]), len(keys[f]))]
            sb = {f'{i}': base[f][k] for i, k in enumerate(ks)}; sc = {f'{i}': cand[f][k] for i, k in enumerate(ks)}
            d.append(fold_jf(sc)[2] - fold_jf(sb)[2])
        diffs.append(np.mean(d))
    return np.percentile(diffs, [2.5, 97.5])


def table(out, split, folds, named):
    res = {n: load(p, folds) for n, p in named}
    base = named[0][0]
    lines = [f'| method | ' + ' | '.join(f'{split}{f} J/F/J&F' for f in folds) + ' | mean J&F | vs ' + base + ' (95% CI) |',
             '|---' * (len(folds) + 3) + '|']
    means = {}
    for n, _ in named:
        jf = [fold_jf(res[n][f]) for f in folds]
        means[n] = np.mean([x[2] for x in jf])
        ci = '' if n == base else '%+.2f (%+.2f ~ %+.2f)' % ((means[n] - means[base]), *boot(res[base], res[n], folds))
        lines.append(f'| {n} | ' + ' | '.join('%.1f / %.1f / %.2f' % x for x in jf) + ' | %.2f | %s |' % (means[n], ci))
    open(out, 'a').write('\n'.join(lines) + '\n\n')
    print('\n'.join(lines), file=sys.stderr)
    return res, means


if __name__ == '__main__':
    mode, out = sys.argv[1], sys.argv[2]
    if mode == 'table':
        split, folds = sys.argv[3], [int(x) for x in sys.argv[4].split(',')]
        table(out, split, folds, [tuple(x.split('=', 1)) for x in sys.argv[5:]])
    else:
        folds = [int(x) for x in sys.argv[3].split(',')]
        named = [tuple(x.split('=', 1)) for x in sys.argv[4:]]
        res, means = table(out, 'val', folds, named)
        base = named[0][0]
        best = max((n for n, _ in named[1:]), key=lambda n: means[n])
        wins = sum(fold_jf(res[best][f])[2] > fold_jf(res[base][f])[2] for f in folds)
        go = means[best] - means[base] >= 0.5 and wins >= 2
        msg = f'best candidate {best}: {means[best] - means[base]:+.2f} J&F, wins {wins}/{len(folds)} folds -> {"GO" if go else "NO-GO"}'
        open(out, 'a').write(f'**Decision:** {msg}\n\n')
        print(msg, file=sys.stderr)
        print(best if go else 'NOGO')
