"""Web meshes of the elf's generated whole-body interior (elf_body_gen.py) with her skin (the input), for a three.js page.
Tissue groups from the label tree (bone, muscle, fat, lungs and airway, gut, heart, liver, other organs, vessels, breast,
brain); each group's surface by marching cubes on its mask smoothed by one voxel, simplified (fast_simplification) to a
triangle budget per group. Coordinates: mm, RAS, centred on her body. Writes <out>/elf_body_meshes.json
(per mesh: name, colour, ml, base64 Int16 positions in mm, base64 Uint32 indices).
args: <elf_body dir> <gen npz> <elf_pipe dir> <out dir>"""
import os, sys, json, base64, numpy as np, fast_simplification
from scipy import ndimage as ndi
from skimage import measure
from huggingface_hub import hf_hub_download
ed, genf, src, out = sys.argv[1:5]; os.makedirs(out, exist_ok=True)
R = 'gardianofthedarkness/totalsegmentator-ct-v201'
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', '..', '..', 'model_to_vrm', 'common')); from vault import get
I = json.load(open(hf_hub_download(R, 'body_cache_v1/index.json', repo_type='dataset', token=get('huggingface'))))
tn = I['target_names']; par = I['parent']; leaves = I['leaves']
def path(t):
    p = [tn[t]]
    while par[t] is not None and par[t] >= 0: t = par[t]; p.append(tn[t])
    return p
GROUPS = [('bone', (0.93, 0.89, 0.78), lambda n, p: 'skeletal element' in p or 'subdivision of skeletal system' in p),
          ('muscle', (0.75, 0.27, 0.25), lambda n, p: 'muscle organ' in p or n == 'class:other lean'),
          ('fat', (0.98, 0.83, 0.42), lambda n, p: 'adipose tissue' in p),
          ('lungs and airway', (0.45, 0.68, 0.95), lambda n, p: 'lobe of lung' in p),
          ('gut', (0.85, 0.62, 0.48), lambda n, p: 'subdivision of digestive tract' in p),
          ('heart', (0.80, 0.10, 0.20), lambda n, p: n in ('heart', 'atrial_appendage_left')),
          ('liver', (0.55, 0.25, 0.20), lambda n, p: n == 'liver'),
          ('vessels', (0.25, 0.30, 0.85), lambda n, p: 'blood vessel' in p),
          ('breast', (0.98, 0.70, 0.75), lambda n, p: 'breast' in p),
          ('brain', (0.90, 0.65, 0.72), lambda n, p: n == 'brain'),
          ('other organs', (0.45, 0.70, 0.40), lambda n, p: 'gland' in p or 'organism subdivision' in p or n.startswith('kidney'))]
BUDGET = {'bone': 120000, 'muscle': 90000, 'fat': 60000}
gi = np.full(len(leaves) + 1, -1, np.int64)
for k, l in enumerate(leaves):
    n = tn[l]; p = path(l); gi[k] = next((g for g, (_, _, f) in enumerate(GROUPS) if f(n, p)), -1)
e = np.load(os.path.join(ed, 'elf.npz')); corner = e['corner_mm']; S = float(e['scale_mm_per_unit'])
pred = np.load(genf)['pred'].astype(np.int64); body = np.unpackbits(e['body'])[:np.prod(e['body_shape'])].reshape(e['body_shape']).astype(bool)
G = np.where(body, gi[np.minimum(pred, len(leaves))], -1)
V0 = np.load(os.path.join(src, 'parts/orig_colours.npz'))['V'].astype(np.float64); F0 = np.load(os.path.join(src, 'parts/orig_normals.npz'))['F'].astype(np.int64)
skin = np.c_[-V0[:, 0], -V0[:, 1], V0[:, 2]] * S; centre = (skin.min(0) + skin.max(0)) / 2
b64 = lambda a: base64.b64encode(np.ascontiguousarray(a).tobytes()).decode()
def pack(name, col, v, f, ml, target):
    if len(f) > target: v, f = fast_simplification.simplify(v.astype(np.float32), f.astype(np.int64), 1 - target / len(f))
    return dict(name=name, colour=col, ml=round(ml, 1), tris=int(len(f)), pos=b64(np.round(v - centre).astype(np.int16)), idx=b64(f.astype(np.uint32)))
import trimesh
sk = trimesh.Trimesh(skin, F0, process=False); sk.merge_vertices()                                 # the mesh is cut into 378 pieces along texture seams: weld before simplifying, or the seams open
meshes = [pack('skin (input)', (0.85, 0.85, 0.9), np.asarray(sk.vertices), np.asarray(sk.faces), body.sum() * 8 / 1000, 120000)]
stats = {}
for g, (name, col, _) in enumerate(GROUPS):
    m = G == g; n = int(m.sum()); stats[name] = round(n * 8 / 1e6, 2)
    if n < 500: continue
    ii = np.argwhere(m); a = np.maximum(ii.min(0) - 3, 0); b = ii.max(0) + 4
    sub = ndi.gaussian_filter(m[a[0]:b[0], a[1]:b[1], a[2]:b[2]].astype(np.float32), 1.0)
    v, f, _, _ = measure.marching_cubes(np.pad(sub, 1), 0.5, step_size=2 if n > 2e6 else 1); v = corner + (v - 1 + a) * 2.0
    meshes.append(pack(name, col, v, f, n * 8 / 1000, BUDGET.get(name, 40000))); print(name, 'litres', stats[name], 'tris', meshes[-1]['tris'], flush=True)
json.dump(dict(meshes=meshes, litres=stats, body_litres=round(body.sum() * 8 / 1e6, 1)), open(os.path.join(out, 'elf_body_meshes.json'), 'w'))
print('MB', round(os.path.getsize(os.path.join(out, 'elf_body_meshes.json')) / 1e6, 1))
