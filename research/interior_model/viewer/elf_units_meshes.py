"""C2 of plan-body-compartments: the elf as body units from both arms of the small A/B, for the three.js page.
  units arm  gen_units30m.npz: decoded unit per voxel (units index leaf k = unit k), then the labeller's sub-token piece rule
  leaf arm   gen_leaf30m.npz: decoded leaves -> units by the labeller (body_units.Cutter.units_of, as on the truth)
Per arm: pieces per unit inside her body (raw and after the rule), and meshes per tissue family (marching cubes on each
family's mask smoothed by one voxel, simplified). The skin goes in its own file (shared by both arms).
Writes <out>/skin.json, <out>/<arm>.json, <out>/pieces.json. env ARMS: gen tags (default units30m,leaf30m; a tag
starting with 'leaf' is a leaf-trained arm, any other a units arm), e.g. c3_ctrl,c3_hint,c3_hint_off,c3_nohint (C3).
With elf_body/elf_cover.npz (her hair and loose cloth, C3), pieces.json also gets per arm the tissue litres decoded
inside that cover. args: <elf_body dir> <elf_pipe dir> <out dir>"""
import os, sys, json, base64, numpy as np, fast_simplification, cc3d, trimesh
from scipy import ndimage as ndi
from skimage import measure
from huggingface_hub import hf_hub_download, snapshot_download
ed, src, out = sys.argv[1:4]; os.makedirs(out, exist_ok=True)
R = 'gardianofthedarkness/totalsegmentator-ct-v201'
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, '..', '..', '..', 'model_to_vrm', 'common')); from vault import get
sys.path.insert(0, os.path.join(HERE, '..')); import body_units as bu
tok = get('huggingface')
root = snapshot_download(R, repo_type='dataset', token=tok, allow_patterns=['body_cache_v1/index.json', 'body_units/body_units_v1.json'])
ARMS = os.environ.get('ARMS', 'units30m,leaf30m').split(',')
for f in ['gen_%s.npz' % a for a in ARMS]:                                               # a result already in <elf_body dir> is used as it is (another character's folder)
    if not os.path.exists(os.path.join(ed, f)): hf_hub_download(R, 'elf_body/' + f, repo_type='dataset', token=tok, local_dir=os.path.dirname(ed.rstrip('/\\')))
rules = json.load(open(os.path.join(root, 'body_units/body_units_v1.json'))); fu = rules['final_units']
Cut = bu.Cutter(os.path.join(root, 'body_cache_v1'), rules); NONE = Cut.I['none']; leafL = np.array(Cut.I['leaves'])
to_final = np.array([fu.index(rules['merge'].get(u, u)) for u in Cut.units], np.int64); OUTU = fu.index('outside')
e = np.load(os.path.join(ed, 'elf.npz')); corner = e['corner_mm']; S = float(e['scale_mm_per_unit'])
body = np.unpackbits(e['body'])[:np.prod(e['body_shape'])].reshape(e['body_shape']).astype(bool)

def small_rule(u):
    """the labeller's sub-token piece rule on a final-unit map"""
    T = bu.TOKEN_ML / bu.VOX_ML; NU = len(fu); b = (u >= 0) & (u != OUTU)
    lab, n = cc3d.connected_components(np.where(b, u + 1, 0), connectivity=26, return_N=True); lab = lab.astype(np.int64)
    size = np.bincount(lab.ravel(), minlength=n + 1); sm = size < T; sm[0] = False; a = sm[lab]
    if not a.any(): return u
    ring = ndi.binary_dilation(a, np.ones((3, 3, 3), bool)) & ~a; pl = ndi.maximum_filter(np.where(a, lab, 0), 3)[ring]; ul = u[ring]
    ok = (pl > 0) & (ul >= 0) & (ul != OUTU); h = np.bincount(pl[ok] * NU + ul[ok], minlength=(n + 1) * NU).reshape(n + 1, NU)
    best = h.argmax(1); take = h[np.arange(n + 1), best] * 2 > h.sum(1); u = u.copy(); m = a & take[lab]; u[m] = best[lab[m]]; return u
def pieces(u):
    r = {}
    for k in np.unique(u[body & (u >= 0)]):
        if k == OUTU: continue
        lab, n = cc3d.connected_components(body & (u == k), connectivity=26, return_N=True)
        sz = np.bincount(lab.ravel())[1:]; r[fu[k]] = dict(pieces=int(n), ml=round(float(sz.sum()) * bu.VOX_ML, 1), stray_ml=round(float(sz.sum() - sz.max()) * bu.VOX_ML, 1))
    return r

FAM = [('bone', (0.93, 0.89, 0.78), lambda n: n.startswith('bone')),
       ('muscle', (0.75, 0.27, 0.25), lambda n: n.startswith('muscle') or n.startswith('longus colli')),
       ('fat', (0.98, 0.83, 0.42), lambda n: n == 'fat layer'),
       ('lungs', (0.45, 0.68, 0.95), lambda n: n.startswith('lung')),
       ('gut', (0.85, 0.62, 0.48), lambda n: n == 'gut'),
       ('heart', (0.80, 0.10, 0.20), lambda n: n in ('heart', 'atrial appendage left')),
       ('liver', (0.55, 0.25, 0.20), lambda n: n == 'liver'),
       ('vessels', (0.25, 0.30, 0.85), lambda n: n == 'vessels'),
       ('breast', (0.98, 0.70, 0.75), lambda n: n.startswith('breast')),
       ('brain and cord', (0.90, 0.65, 0.72), lambda n: n in ('brain', 'spinal cord')),
       ('other soft', (0.62, 0.60, 0.66), lambda n: n == 'other soft'),
       ('other organs', (0.45, 0.70, 0.40), lambda n: n != 'outside')]
fam = np.array([next(g for g, (_, _, f) in enumerate(FAM) if f(n)) if n != 'outside' else -1 for n in fu] + [-1], np.int64)
BUDGET = {'bone': 100000, 'muscle': 70000, 'fat': 50000, 'other soft': 50000}
V0 = np.load(os.path.join(src, 'parts/orig_colours.npz'))['V'].astype(np.float64); F0 = np.load(os.path.join(src, 'parts/orig_normals.npz'))['F'].astype(np.int64)
skin = np.c_[-V0[:, 0], -V0[:, 1], V0[:, 2]] * S; centre = (skin.min(0) + skin.max(0)) / 2
b64 = lambda a: base64.b64encode(np.ascontiguousarray(a).tobytes()).decode()
def pack(name, col, v, f, ml, target):
    if len(f) > target: v, f = fast_simplification.simplify(v.astype(np.float32), f.astype(np.int64), 1 - target / len(f))
    return dict(name=name, colour=col, ml=round(ml, 1), tris=int(len(f)), pos=b64(np.round(v - centre).astype(np.int16)), idx=b64(f.astype(np.uint32)))
if not os.path.exists(os.path.join(out, 'skin.json')):
    sk = trimesh.Trimesh(skin, F0, process=False); sk.merge_vertices()                              # 378 seam pieces: weld before simplifying
    json.dump(dict(meshes=[pack('skin (input)', (0.85, 0.85, 0.9), np.asarray(sk.vertices), np.asarray(sk.faces), body.sum() * 8 / 1000, 100000)]), open(os.path.join(out, 'skin.json'), 'w'))

PC = json.load(open(os.path.join(out, "pieces.json"))) if os.path.exists(os.path.join(out, "pieces.json")) else {}   # runs add to it
cvf = os.path.join(ed, 'elf_cover.npz'); COVER = None
if os.path.exists(cvf): z_ = np.load(cvf); COVER = np.unpackbits(z_['cover'])[:np.prod(z_['shape'])].reshape(z_['shape']).astype(bool) & body
if COVER is not None and not os.path.exists(os.path.join(out, 'cover.json')):                  # her hair and loose cloth, for the C3 page
    ii = np.argwhere(COVER); a = np.maximum(ii.min(0) - 3, 0); b = ii.max(0) + 4
    v, f, _, _ = measure.marching_cubes(np.pad(ndi.gaussian_filter(COVER[a[0]:b[0], a[1]:b[1], a[2]:b[2]].astype(np.float32), 1.0), 1), 0.5, step_size=2); v = corner + (v - 1 + a) * 2.0
    json.dump(dict(meshes=[pack('hair and loose cloth', (0.95, 0.55, 0.15), v, f, COVER.sum() * 8 / 1000, 60000)]), open(os.path.join(out, 'cover.json'), 'w'))
for arm in ARMS:
    pred = np.load(os.path.join(ed, 'gen_%s.npz' % arm))['pred'].astype(np.int64)
    if not arm.startswith('leaf'):
        raw = np.where(pred == NONE, -1, pred); u = small_rule(raw)
    else:
        nodes = np.where(pred == NONE, NONE, leafL[np.minimum(pred, len(leafL) - 1)]).astype(np.uint16)
        U = Cut.units_of(dict(nodes=nodes, idx=e['idx'], seg=e['seg'], segpos=e['segpos']), merged=False)
        raw = np.where(U < 0, -1, to_final[np.maximum(U, 0)]); u = small_rule(raw)
    raw = np.where(body, raw, -1); u = np.where(body, u, -1)
    PC[arm] = dict(raw=pieces(raw), rule=pieces(u))
    if COVER is not None:
        PC[arm]['cover_litres'] = round(float(COVER.sum()) * 8e-6, 2); PC[arm]['cover_tissue_litres'] = round(float((COVER & (u >= 0) & (u != OUTU)).sum()) * 8e-6, 2)
        if 'DC' not in globals(): DC = ndi.distance_transform_edt(~(body & ~COVER)) * 2.0          # mm from her body under the cover
        T = COVER & (u >= 0) & (u != OUTU); PC[arm]['cover_tissue_by_mm'] = {'%d-%s' % (lo, hi if hi < 1e9 else 'up'): [round(float((T & (DC > lo) & (DC <= hi)).sum()) * 8e-6, 2), round(float((COVER & (DC > lo) & (DC <= hi)).sum()) * 8e-6, 2)] for lo, hi in ((0, 8), (8, 16), (16, 32), (32, 1e9))}
        print(arm, 'tissue in her hair/cloth', PC[arm]['cover_tissue_litres'], 'of', PC[arm]['cover_litres'], 'L | by mm from her body (tissue, cover)', PC[arm]['cover_tissue_by_mm'], flush=True)
    tot = lambda d: sum(v['pieces'] for v in d.values())
    print(arm, 'pieces raw', tot(PC[arm]['raw']), 'after rule', tot(PC[arm]['rule']), flush=True)
    G = fam[np.where(u < 0, len(fu), u)]; meshes = []
    for g, (name, col, _) in enumerate(FAM):
        m = G == g; n = int(m.sum())
        if n < 500: continue
        ii = np.argwhere(m); a = np.maximum(ii.min(0) - 3, 0); b = ii.max(0) + 4
        sub = ndi.gaussian_filter(m[a[0]:b[0], a[1]:b[1], a[2]:b[2]].astype(np.float32), 1.0)
        v, f, _, _ = measure.marching_cubes(np.pad(sub, 1), 0.5, step_size=2 if n > 2e6 else 1); v = corner + (v - 1 + a) * 2.0
        meshes.append(pack(name, col, v, f, n * 8 / 1000, BUDGET.get(name, 30000)))
    json.dump(dict(meshes=meshes, body_litres=round(body.sum() * 8 / 1e6, 1)), open(os.path.join(out, arm + '.json'), 'w'))
    print(arm, 'MB', round(os.path.getsize(os.path.join(out, arm + '.json')) / 1e6, 1), flush=True)
json.dump(PC, open(os.path.join(out, 'pieces.json'), 'w'), indent=1)
