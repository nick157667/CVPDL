"""Grouped bar chart: mIoU change vs. the original INSID3 for
  (a) Self-Support only   (b) Self-Support + leak gate (final)
under the paper setting (authors' env., official data, CRF, full episodes).
The original is the zero line.

Usage (insid3/): python tools/plot_three_methods.py -> outputs/report/three_methods.png
"""
import glob, re
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

NAMES = [('coco', 'COCO-20i', 4), ('lvis', 'LVIS-92i', 10), ('pascal', 'PASCAL-Part', 4),
         ('paco', 'PACO-Part', 4), ('isic', 'ISIC', 1), ('suim', 'SUIM', 1),
         ('isaid', 'iSAID', 3), ('lung', 'Chest X-ray', 1)]


def read(pattern):
    out = {}
    for f in glob.glob(pattern):
        m = re.search(r'ref-\w+-(\w+?)(?:-f(\d))?\.log$', f)
        v = re.findall(r'^mIoU = ([\d.]+)', open(f).read(), re.M)
        if m and v:
            out.setdefault(m.group(1), {})[int(m.group(2) or 0)] = float(v[-1])
    return out


orig = read('../insid3_official/output/exp/ref-orig-*.log')
ss = read('output/exp/ref-ss-*.log')
gate = read('output/exp/ref-ssgate-*.log')
mean = lambda d, k, n: sum(d[k].values()) / n
labels, d_ss, d_gate, base = [], [], [], []
for k, name, n in NAMES:
    o = mean(orig, k, n)
    labels.append(name); base.append(o)
    d_ss.append(mean(ss, k, n) - o); d_gate.append(mean(gate, k, n) - o)
labels.append('Average'); base.append(sum(base) / len(base))
d_ss.append(sum(d_ss) / len(d_ss)); d_gate.append(sum(d_gate) / len(d_gate))

ORANGE, BLUE, GRAY, INK = '#f47230', '#257de0', '#8a8a8a', '#191919'
fig, ax = plt.subplots(figsize=(10, 4.4))
x = range(len(labels)); w = 0.38
ax.bar([i - w / 2 - 0.01 for i in x], d_ss, w, color=ORANGE, label='Self-Support only')
ax.bar([i + w / 2 + 0.01 for i in x], d_gate, w, color=BLUE, label='Self-Support + leak gate (final)')
for i, (a, b) in enumerate(zip(d_ss, d_gate)):
    for xx, v in ((i - w / 2, a), (i + w / 2, b)):
        v0 = 0.0 if abs(v) < 0.05 else v
        ax.text(xx, v + (0.08 if v >= 0 else -0.08), f'{v0:+.1f}', ha='center',
                va='bottom' if v >= 0 else 'top', fontsize=8, color=INK)
ax.axhline(0, color=GRAY, lw=1.2)
ax.axvline(len(labels) - 1.5, color='#d0d0d0', lw=0.8, ls='--')
ax.set_xticks(list(x)); ax.set_xticklabels([f'{l}\n(orig {b:.1f})' for l, b in zip(labels, base)], fontsize=8)
ax.set_ylabel('Δ mIoU vs. original INSID3\n(0 = original)')
ax.set_ylim(min(d_ss + d_gate) - 0.6, max(d_ss + d_gate) + 0.6)
ax.set_title('Three methods compared (authors\' env., official data, CRF, full test episodes)', loc='left', fontsize=10, pad=24)
ax.legend(frameon=False, fontsize=8, loc='lower right', bbox_to_anchor=(1.0, 1.0), ncol=2)
for s in ('top', 'right'):
    ax.spines[s].set_visible(False)
ax.grid(axis='y', color='#e6e6e6', lw=0.8); ax.set_axisbelow(True)
plt.tight_layout()
plt.savefig('outputs/report/three_methods.png', dpi=150)
print('saved outputs/report/three_methods.png')
