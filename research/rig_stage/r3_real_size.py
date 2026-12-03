"""The elf's real size from her proportions (the model's own metric size is arbitrary: an AI-generated mesh).
  measure   on her left leg (lattice skin + warped atlas bones), the ANSUR II measures with a clean definition there:
            heights from the floor (lowest sole point) to the lateral femoral epicondyle (most lateral point of the distal
            femur), mid-patella and the lateral malleolus (most lateral point of the distal fibula); tape girths (convex hull
            of the horizontal skin cut, as a tape bridges hollows) just above the patella, the calf's largest and the ankle's
            smallest above the malleolus; foot length and breadth (sole extents along / across the foot's long axis).
  regress   ANSUR II women, age range AGE (default 20-35, the elf's profile), log measures ~ multivariate normal (mean mu,
            covariance S). Her log measures in file units m, real = m + log s: the most likely log s maximises the
            density, log s = 1' S^-1 (mu - m) / 1' S^-1 1, standard error 1 / sqrt(1' S^-1 1). Also: how typical her
            proportions are (Mahalanobis distance of the residual against the women) and which measures stand out.
  E:\\splat\\.venv-sim\\Scripts\\python.exe r3_real_size.py <lattice npz> <ansur female csv> <out json>"""
import sys, os, json, numpy as np, csv, pyvista as pv
from scipy.spatial import ConvexHull
from scipy.stats import chi2
LAT, CSV, OUT = sys.argv[1:4]; env = os.environ.get
L = np.load(LAT); S, F = L['skin_rest'].astype(float), L['skin_F']; mesh = pv.PolyData(S, np.c_[np.full(len(F), 3), F].ravel())
FD = env('FD', r'E:\figures\elf_pipe\anatomy_dense'); R = np.load(os.path.join(FD, 'muscle_repair.npz')); an = [str(x) for x in np.load(os.path.join(FD, 'atlas_warp.npz'))['names']]
bone = lambda n: R['V'][R['obj'] == an.index(n)].astype(float)
fem, pat, fib = bone('Femur.l'), bone('Patella.l'), bone('Fibula.l')
side = np.sign(fem[:, 0].mean())                                                    # lateral = away from the midline
floor = S[:, 2].min()
tal = bone('Talus.l')
def lateral_tip(P, below):                                                           # the joint's neighbour bone marks the level
    Q = P[P[:, 2] <= below]; return Q[np.argmax(side * Q[:, 0])]
epi, mal = lateral_tip(fem, pat[:, 2].max()), lateral_tip(fib, tal[:, 2].max())
def girth(z):
    c = mesh.slice(normal='z', origin=(0, 0, z))
    if c.n_points < 3: return np.nan
    cc = c.connectivity(); best = 0.0
    for r in np.unique(cc.point_data['RegionId']):
        p = np.asarray(cc.extract_points(cc.point_data['RegionId'] == r).points)[:, :2]
        if len(p) >= 3: best = max(best, ConvexHull(p).area)                         # 2-D hull 'area' = perimeter
    return best
zs = lambda a, b: np.linspace(a, b, 60)[1:-1]
knee_lo, knee_hi = pat[:, 2].min(), pat[:, 2].max()
g_calf = max(girth(z) for z in zs(mal[2], knee_lo)); g_ank = min(girth(z) for z in zs(mal[2], mal[2] + 0.5 * (knee_lo - mal[2])))
foot = S[S[:, 2] < mal[2]][:, :2]; ax_ = np.linalg.svd(foot - foot.mean(0), full_matrices=False)[2]; pr = (foot - foot.mean(0)) @ ax_.T
m = {'lateralfemoralepicondyleheight': epi[2] - floor, 'kneeheightmidpatella': pat[:, 2].mean() - floor, 'lateralmalleolusheight': mal[2] - floor,
     'lowerthighcircumference': girth(knee_hi), 'calfcircumference': g_calf, 'anklecircumference': g_ank, 'footlength': np.ptp(pr[:, 0]), 'footbreadthhorizontal': np.ptp(pr[:, 1])}
print('elf, file units (m):', {k: round(v, 4) for k, v in m.items()})
rows = list(csv.DictReader(open(CSV, encoding='latin-1'))); a0, a1 = (float(x) for x in env('AGE', '20-35').split('-'))
rows = [r for r in rows if a0 <= float(r['Age']) <= a1]; keys = list(m)
Y = np.log(np.array([[float(r[k]) for k in keys] for r in rows]) / 1000.0)           # ANSUR in mm -> m
mu, Sg = Y.mean(0), np.cov(Y.T); Si = np.linalg.inv(Sg); one = np.ones(len(keys)); lm = np.log(np.array([m[k] for k in keys]))
ls = one @ Si @ (mu - lm) / (one @ Si @ one); se = 1 / np.sqrt(one @ Si @ one); s = float(np.exp(ls))
# robust fit: each measure weighted by a Cauchy weight of its standardised miss, scale = the median miss (no set threshold)
sd = np.sqrt(np.diag(Sg)); w = np.ones(len(keys))
for _ in range(100):
    lr = (w / sd ** 2) @ (mu - lm) / (w / sd ** 2).sum(); zr = (lm + lr - mu) / sd; c = np.median(np.abs(zr)); w_new = 1 / (1 + (zr / c) ** 2)
    if np.allclose(w_new, w, atol=1e-9): break
    w = w_new
ser = float(np.sqrt(1 / (w / sd ** 2).sum()))
res = lm + ls - mu; d2 = float(res @ Si @ res); pct = float(chi2.cdf(d2, len(keys) - 1))
zsc = res / np.sqrt(np.diag(Sg))
out = dict(n_women=len(rows), age=[a0, a1], scale=s, scale_95=[float(np.exp(ls - 1.96 * se)), float(np.exp(ls + 1.96 * se))], measures_file_m=m,
           measures_real_mm={k: round(1e3 * m[k] * s, 1) for k in keys}, women_median_mm={k: round(1e3 * float(np.exp(mu[i])), 1) for i, k in enumerate(keys)},
           robust_scale=float(np.exp(lr)), robust_scale_95=[float(np.exp(lr - 1.96 * ser)), float(np.exp(lr + 1.96 * ser))], robust_weights={k: round(float(w[i]), 3) for i, k in enumerate(keys)},
           robust_z={k: round(float(zr[i]), 2) for i, k in enumerate(keys)}, z_scores={k: round(float(zsc[i]), 2) for i, k in enumerate(keys)}, mahalanobis_d2=d2, share_of_women_more_typical=pct)
json.dump(out, open(OUT, 'w'), indent=1)
print('women %d (age %g-%g); scale x%.3f (95%% %.3f-%.3f); her proportions are less typical than %.0f%% of these women' % (len(rows), a0, a1, s, *out['scale_95'], 100 * pct))
print('robust: scale x%.3f (95%% %.3f-%.3f)' % (out['robust_scale'], *out['robust_scale_95']))
for k in keys: print('  %-32s robust weight %.2f, z %+.2f, elf at robust size %7.1f mm' % (k, out['robust_weights'][k], out['robust_z'][k], 1e3 * m[k] * out['robust_scale']))
for k in keys: print('  %-32s elf at real size %7.1f mm | women median %7.1f mm | z %+.2f' % (k, out['measures_real_mm'][k], out['women_median_mm'][k], out['z_scores'][k]))
