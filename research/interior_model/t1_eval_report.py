"""Summary of t1_eval.json: per family spread of Dice / surface Dice, topology errors, what predicts failure (rarity,
thickness, size), and train vs validation for the weakest leaves. Writes a figure next to the json.
usage: t1_eval_report.py <data dir>"""
import os, sys, json, numpy as np
from scipy.stats import spearmanr
import matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt

D = sys.argv[1]; R = json.load(open(os.path.join(D, 't1_eval.json')))
arms = [k for k in R[0] if isinstance(R[0][k], dict)]
def agg(rows, f): return {k: f([r for r in rows if r['leaf'] == k]) for k in sorted({r['leaf'] for r in rows})}
for arm in arms:
    print('\n=====', arm)
    for split in ('val', 'train'):
        rs = [r for r in R if r['split'] == split]
        d = np.array([r[arm]['dice'] for r in rs]); s = np.array([r[arm]['nsd'] for r in rs])
        print('%-5s leaf-scan pairs %d  dice mean %.3f median %.3f p10 %.3f sd %.3f | surface dice mean %.3f p10 %.3f' % (split, len(rs), d.mean(), np.median(d), np.percentile(d, 10), d.std(), s.mean(), np.percentile(s, 10)))
    rs = [r for r in R if r['split'] == 'val']
    print('per family (val): n leaves | dice median p10 min sd | surface dice median | pieces wrong | tunnels wrong | cavities wrong')
    for f in sorted({r['fam'] for r in rs}):
        q = [r for r in rs if r['fam'] == f]; d = np.array([r[arm]['dice'] for r in q]); s = np.array([r[arm]['nsd'] for r in q])
        bt = np.array([r['topo_t'] for r in q]); bp = np.array([r[arm]['topo_p'] for r in q]); w = (bt != bp).mean(0)
        print('  %-34s %3d | %.3f %.3f %.3f %.3f | %.3f | %4.0f%% %4.0f%% %4.0f%%' % (f[:34], len({r['leaf'] for r in q}), np.median(d), np.percentile(d, 10), d.min(), d.std(), np.median(s), *(100 * w)))
    bt = np.array([r['topo_t'] for r in rs]); bp = np.array([r[arm]['topo_p'] for r in rs])
    print('topology, all val pairs: truth pieces>1 in %.0f%%; recon pieces more/fewer than truth %.0f%% / %.0f%%; tunnels more/fewer %.0f%% / %.0f%%; cavities more/fewer %.0f%% / %.0f%%' % (
        100 * (bt[:, 0] > 1).mean(), 100 * (bp[:, 0] > bt[:, 0]).mean(), 100 * (bp[:, 0] < bt[:, 0]).mean(), 100 * (bp[:, 1] > bt[:, 1]).mean(), 100 * (bp[:, 1] < bt[:, 1]).mean(), 100 * (bp[:, 2] > bt[:, 2]).mean(), 100 * (bp[:, 2] < bt[:, 2]).mean()))
    # what predicts a leaf's val Dice
    L = agg(rs, lambda q: (np.mean([r[arm]['dice'] for r in q]), q[0]['freq'], np.median([r['thick_mm'] for r in q]), np.median([r['vol_ml'] for r in q])))
    v = np.array(list(L.values()))
    for j, nm in ((1, 'training scans holding it'), (2, 'thickness'), (3, 'volume')):
        print('spearman(val dice, %s) = %.2f' % (nm, spearmanr(v[:, 0], v[:, j])[0]))
    tr = agg([r for r in R if r['split'] == 'train'], lambda q: np.mean([r[arm]['dice'] for r in q]))
    worst = sorted(L, key=lambda k: L[k][0])[:16]
    print('weakest val leaves: val dice | train dice | train scans holding it | thickness mm | volume ml')
    for k in worst: print('  %-34s %.2f | %s | %3d | %5.1f | %7.1f' % (k[:34], L[k][0], '%.2f' % tr[k] if k in tr else ' -- ', L[k][1], L[k][2], L[k][3]))
    if arm == arms[0]:
        fig, ax = plt.subplots(1, 3, figsize=(15, 4.2))
        for a, j, nm, lg in zip(ax, (1, 2, 3), ('training scans holding the leaf (of 100)', 'thickness, largest inscribed diameter (mm)', 'volume (ml)'), (False, True, True)):
            a.scatter(v[:, j], v[:, 0], s=10, alpha=.6); a.set_xlabel(nm); a.set_ylabel('val Dice (%s)' % arm); a.grid(alpha=.3)
            if lg: a.set_xscale('log')
        ax[1].axvline(16, color='r', ls='--', lw=1); ax[1].text(16, .02, ' token 16 mm', color='r')
        both = [k for k in L if k in tr]; ax2 = fig.add_axes([.0, 0, 0, 0]); ax2.set_visible(False)
        plt.tight_layout(); plt.savefig(os.path.join(D, 't1_eval_dice_vs.png'), dpi=110)
        fig, a = plt.subplots(figsize=(5, 5)); a.scatter([tr[k] for k in both], [L[k][0] for k in both], s=10, alpha=.6)
        a.plot([0, 1], [0, 1], 'k--', lw=.8); a.set_xlabel('train Dice'); a.set_ylabel('val Dice'); a.set_title('per leaf, %s' % arm); a.grid(alpha=.3)
        plt.tight_layout(); plt.savefig(os.path.join(D, 't1_eval_train_val.png'), dpi=110)
