"""Stage 0 of interior-model-plan-v9: the free measurements, no training. One GPU (T4 or L4 is enough).
On the validation windows saved by a finished generator run (its samples.npz), with that run's model:
  tolerance (M1)  true codes plus Gaussian error of 0, 1/8, 1/4, 1/2 and 1 times the generator's own code error (RMS per
                  window), decoded: pieces and agreement. Is the decoder forgiving of wrong codes?
  anchors (M2)    true codes with everything but spread-out anchors zeroed, decoded: agreement inside the anchors, for
                  anchors of 1, 2 and 3 tokens per side, against the full decode. Do anchors stand without neighbours?
  ladder (M3)     true codes noised to level t0 (0 pure noise, 1 clean), denoised from there with the usual Euler steps,
                  decoded: pieces and agreement per level. And one forward per level: the error of the implied clean
                  guess, the share of it that follows the input noise, and how alike the rest is between neighbours.
  attention (M5)  per layer, the share of a token's attention on interior tokens within 1, 2 and 4 token steps.
  depth (M4)      agreement and pieces of the saved samples by depth below the skin, against the autoencoder.
Uploads <OUT>/<check>.json after each check; a check whose file is already in the repo is skipped.
env: COMMIT, CACHE (body_units_v1), CODES (codes_t2u), AE (t2u_ae/8_set_rk8/ae.pt), RUN (e1c_flow/30m_x), SIZE (30m),
OUT (v9_checks), CHECKS (tolerance,anchors,ladder,depth), NWIN (0 = all windows; ladder and attention use NLAD, 64),
NSCAN (anchors: 12 scans), SAMPLE_STEPS (32), GPUS. LOCAL=1 with CDIR, KDIR, AEF, FLOW, SAMPLES for a local test."""
import os, sys, json, time, subprocess, urllib.request, numpy as np
t0 = time.time()
E = lambda k, d: type(d)(os.environ.get(k, d))
def log(*a): print('V9 %6.0fs' % (time.time() - t0), *a, flush=True)
SIZES = {'30m': (512, 10), '100m': (768, 14), '300m': (1024, 24)}

def main():
    try: import cc3d
    except ImportError: subprocess.run([sys.executable, '-m', 'pip', 'install', '-q', 'connected-components-3d'], check=True); import cc3d
    import torch, torch.nn.functional as F
    from scipy import ndimage
    repo = sys.argv[1] if len(sys.argv) > 1 else None; LOCAL = os.environ.get('LOCAL'); C_ = os.environ.get('COMMIT', 'main'); OUT = E('OUT', 'v9_checks'); os.makedirs(OUT, exist_ok=True)
    if os.environ.get('GPUS'):
        name = torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'none'
        if not any(g.strip().lower() in name.lower() for g in os.environ['GPUS'].split(',')): log('GPU', name, 'is not one of', os.environ['GPUS'], '- not starting'); sys.exit(3)
    if not os.environ.get('CODE_DIR'):
        os.makedirs('code', exist_ok=True); raw = 'https://raw.githubusercontent.com/gardianofthedarkness/model-to-vrm/%s/research/interior_model/' % C_
        for f in ('tvae.py', 'body_ae.py', 'body_flow.py', 'jobs/t3_encode_job.py'): urllib.request.urlretrieve(raw + f, 'code/' + os.path.basename(f))
        os.environ['CODE_DIR'] = os.path.abspath('code')
    sys.path.insert(0, os.environ['CODE_DIR'])
    from body_flow import BodyFlow, Scan, batch
    from body_ae import BodyAE, decode_grid
    from t3_encode_job import ungroup_into
    RUN = E('RUN', 'e1c_flow/30m_x'); done = set()
    if LOCAL: cdir, kdir, aef, flowf, sampf = (os.environ[k] for k in ('CDIR', 'KDIR', 'AEF', 'FLOW', 'SAMPLES'))
    else:
        from huggingface_hub import snapshot_download, hf_hub_download, HfApi
        sampf = hf_hub_download(repo, RUN + '/samples.npz', repo_type='dataset'); flowf = hf_hub_download(repo, RUN + '/flow.pt', repo_type='dataset')
        CACHE, CODES = E('CACHE', 'body_units_v1'), E('CODES', 'codes_t2u'); sids = sorted({k.split('|')[0] for k in np.load(sampf).files})
        root = snapshot_download(repo, repo_type='dataset', allow_patterns=[CACHE + '/index.json', CODES + '/stats.json'] + [d + '/' + s + '.npz' for s in sids for d in (CACHE, CODES)], max_workers=16)
        cdir, kdir = os.path.join(root, CACHE), os.path.join(root, CODES); aef = hf_hub_download(repo, E('AE', 't2u_ae/8_set_rk8/ae.pt'), repo_type='dataset')
        if os.environ.get('DEPTH'): os.environ['LOCAL_DEPTH'] = hf_hub_download(repo, os.environ['DEPTH'], repo_type='dataset')
        done = {os.path.basename(f)[:-5] for f in HfApi().list_repo_files(repo, repo_type='dataset') if f.startswith(OUT + '/') and f.endswith('.json')}
    def put(name, out):
        json.dump(out, open(os.path.join(OUT, name + '.json'), 'w'), indent=1); log(name, json.dumps(out))
        if repo and not LOCAL:
            from huggingface_hub import HfApi
            HfApi().upload_folder(folder_path=OUT, path_in_repo=OUT, repo_id=repo, repo_type='dataset', commit_message='v9 checks: ' + name)
    I = json.load(open(os.path.join(cdir, 'index.json'))); NONE = I['none']; OUTU = I['leaf_names'].index('outside'); segs = I['segments']
    st = json.load(open(os.path.join(kdir, 'stats.json'))); mean, std = np.array(st['mean'], np.float32), np.array(st['std'], np.float32)
    dev = 'cuda' if torch.cuda.is_available() else 'cpu'; AMP = torch.bfloat16 if dev == 'cpu' or torch.cuda.is_bf16_supported() else torch.float16
    ck = torch.load(aef, map_location=dev, weights_only=False)
    ae = BodyAE(ck['NT'], ck['nout'], C=ck['C'], P=ck['P'], d=ck['d'], depth=ck['depth'], curve=ck['curve'], nref=ck.get('nref', 1)).to(dev); ae.load_state_dict(ck['state_dict']); ae.eval()
    S = np.load(sampf); keys = [k for k in S.files if os.path.exists(os.path.join(kdir, k.split('|')[0] + '.npz'))]
    if E('NWIN', 0): keys = keys[::max(1, len(keys) // E('NWIN', 0))][:E('NWIN', 0)]
    log('windows', len(keys), 'device', dev, torch.cuda.get_device_name(0) if dev == 'cuda' else '')
    npieces = lambda u, w: int(cc3d.connected_components(np.where(w & (u >= 0) & (u != OUTU), u + 1, 0).astype(np.uint16), connectivity=26, return_N=True)[1])
    def dgrid(c): return decode_grid(ae, torch.tensor(c), dev=dev, amp=AMP).astype(np.int64)
    cache = {}
    def scan(sid, depth=False):
        if cache.get('sid') != sid:
            cache.clear(); z = np.load(os.path.join(cdir, sid + '.npz')); k = np.load(os.path.join(kdir, sid + '.npz')); n = z['nodes'].astype(np.int64)
            cache.update(sid=sid, z=z, k=k, grid=k['grid'].astype(np.float32), lab=np.where(n == NONE, -1, n - 1))
        if depth and 'dep' not in cache:
            lab = cache['lab']; cache['dep'] = ndimage.distance_transform_edt(((lab >= 0) & (lab != OUTU)) | (lab < 0)) * 2.0        # mm below the surface; unknown cells are not a surface
        return cache
    def win(key, depth=False):
        """the saved window: token cells, crop boxes, truth labels, window mask"""
        c = scan(key.split('|')[0], depth); sm = S[key].astype(np.float32); idx = sm[:, :3].astype(np.int64); lo = idx.min(0); hi = idx.max(0) + 1
        box = (slice(None),) + tuple(slice(2 * a, 2 * b) for a, b in zip(lo, hi)); vbox = tuple(slice(8 * a, 8 * b) for a, b in zip(lo, hi)); tg = c['lab'][vbox]; w = np.zeros(tg.shape, bool)
        for q in idx - lo: w[q[0] * 8:(q[0] + 1) * 8, q[1] * 8:(q[1] + 1) * 8, q[2] * 8:(q[2] + 1) * 8] = True
        w = w[:tg.shape[0], :tg.shape[1], :tg.shape[2]]; cut = lambda u: u[:tg.shape[0], :tg.shape[1], :tg.shape[2]]
        g = c['grid'].copy(); ungroup_into(g, idx, sm[:, 3:])
        return dict(c=c, idx=idx, gen=sm[:, 3:], box=box, vbox=vbox, tg=tg, w=w, ok=w & (tg >= 0) & (tg != OUTU), cut=cut, T=c['grid'][box], G=g[box])
    CH = [c for c in E('CHECKS', 'tolerance,anchors,ladder,depth').split(',') if c not in done]; log('checks', CH, 'already done', sorted(done))

    if 'tolerance' in CH:
        LAD = [0, 0.125, 0.25, 0.5, 1.0]; res = {f: np.zeros(3) for f in LAD + ['generator', 'truth']}; rel = []; rng = np.random.default_rng(0)
        for n, key in enumerate(keys, 1):
            W = win(key); T, G, tg, w, ok = W['T'], W['G'], W['tg'], W['w'], W['ok']; mc = np.abs(G - T).sum(0) > 0
            rms = float(np.sqrt(((G - T) ** 2)[:, mc].mean())); rel.append(rms / float(T[:, mc].std()))
            def add(name, u): res[name] += [npieces(u, w), (u[ok] == tg[ok]).sum(), ok.sum()]
            for f in LAD: add(f, W['cut'](dgrid(T + f * rms * rng.standard_normal(T.shape).astype(np.float32) * mc[None])))
            add('generator', W['cut'](dgrid(G))); add('truth', tg)
            if n % 10 == 0: log('tolerance', n, {str(k): round(v[0] / n) for k, v in res.items()})
        put('tolerance', dict(windows=len(keys), run=RUN, generator_code_error_over_code_spread=round(float(np.mean(rel)), 3),
            pieces_per_window={str(k): round(v[0] / len(keys), 1) for k, v in res.items()}, agreement={str(k): round(float(v[1] / v[2]), 4) for k, v in res.items()}))

    if 'anchors' in CH:
        res = {}; sids = sorted({k.split('|')[0] for k in keys})[:E('NSCAN', 12)]
        for sid in sids:
            c = scan(sid); grid, lab = c['grid'], c['lab']; G = np.array(grid.shape[1:]); T = G // 2; full = dgrid(grid)
            sh = tuple(min(a, b) for a, b in zip(full.shape, lab.shape)); cut = lambda a: a[:sh[0], :sh[1], :sh[2]]; t = cut(lab)
            for size in (1, 2, 3):                                                       # anchor edge in tokens; three tokens of gap between anchors, whatever their size
                step = size + 3; ax = [np.zeros(T[d], bool) for d in range(3)]
                for o in range(size):
                    for d in range(3): ax[d][o::step] = True
                m = ax[0][:, None, None] & ax[1][None, :, None] & ax[2][None, None, :]
                mc = np.repeat(np.repeat(np.repeat(m, 2, 0), 2, 1), 2, 2); mc = np.pad(mc, [(0, g - s) for g, s in zip(G, mc.shape)])
                lone = dgrid(grid * mc[None]); mv = cut(np.repeat(np.repeat(np.repeat(mc, 4, 0), 4, 1), 4, 2)); ok = mv & (t >= 0) & (t != OUTU)
                r = res.setdefault(size, np.zeros(3)); r += [(cut(lone)[ok] == t[ok]).sum(), (cut(full)[ok] == t[ok]).sum(), ok.sum()]
            log('anchors', sid, {s: (res[s][:2] / res[s][2]).round(3).tolist() for s in res})
        put('anchors', dict(scans=len(sids), gap_tokens=3, **{('anchor of %d token(s) per side' % s): dict(alone=round(float(res[s][0] / res[s][2]), 4), with_all_neighbours=round(float(res[s][1] / res[s][2]), 4)) for s in res}))

    if 'depth' in CH:
        edges = [0, 16, 32, 64, 1e9]; nb = 4; acc = {m: np.zeros((nb, 2)) for m in ('gen', 'ae')}; pcs = {m: np.zeros(nb) for m in ('gen', 'ae', 'truth')}; vox = np.zeros(nb)
        for n, key in enumerate(keys, 1):
            W = win(key, depth=True); tg, w, ok = W['tg'], W['w'], W['ok']; d = W['c']['dep'][W['vbox']]; b = np.digitize(d, edges) - 1
            P = dict(gen=W['cut'](dgrid(W['G'])), ae=W['cut'](dgrid(W['T'])), truth=tg)
            for k in range(nb):
                m = ok & (b == k); vox[k] += m.sum()
                for q in ('gen', 'ae'): acc[q][k] += [(P[q][m] == tg[m]).sum(), m.sum()]
            for q, u in P.items():
                cc, nc = cc3d.connected_components(np.where(w & (u >= 0) & (u != OUTU), u + 1, 0).astype(np.uint16), connectivity=26, return_N=True)
                if nc: pcs[q] += np.histogram(ndimage.mean(d, cc, np.arange(1, nc + 1)), edges)[0]
            if n % 10 == 0: log('depth', n)
        put('depth', dict(windows=len(keys), run=RUN, bins_mm=['0-16', '16-32', '32-64', '64+'], voxel_share=(vox / vox.sum()).round(3).tolist(),
            agreement_generator=(acc['gen'][:, 0] / acc['gen'][:, 1]).round(4).tolist(), agreement_autoencoder=(acc['ae'][:, 0] / acc['ae'][:, 1]).round(4).tolist(),
            pieces_per_litre={q: (pcs[q] / (vox * 8e-6)).round(1).tolist() for q in pcs}))

    if 'ladder' in CH:
        d_, layers = SIZES[E('SIZE', '30m')]; c0 = torch.load(flowf, map_location='cpu', weights_only=False)
        fl = BodyFlow(C=64, fdim=c0['state_dict']['fin.0.weight'].shape[1], nseg=len(segs), d=d_, layers=layers, rot=c0.get('rot', False), fine=c0.get('fine', False), xpred=c0.get('xpred', False), lam=c0.get('lam'), geo=c0.get('geo', False), lf=c0.get('lf', False), daxis=c0.get('daxis', False), lamz=c0.get('lamz'), group=c0.get('group', False)).to(dev); fl.load_state_dict(c0['state_dict']); fl.eval(); FD = c0['state_dict']['fin.0.weight'].shape[1]
        DQ = c0.get('foot', False); DEP = np.load(os.environ['LOCAL_DEPTH']) if (c0.get('daxis') or DQ) else None; del c0
        STEPS = E('SAMPLE_STEPS', 32); LAD = [0.0, 0.25, 0.5, 0.75, 0.875]; rng = np.random.default_rng(0); NL_ = E('NLAD', 64); lk = keys[::max(1, len(keys) // NL_)][:NL_]
        res = {t: np.zeros(3) for t in LAD}; ref = np.zeros((3, 3)); split = {t: [] for t in LAD}; reach = 0; base = 0
        def fwd(sc, ii, ss, c, z, t):
            b = batch([(sc, ii, ss, c, z, np.full(len(ii), t, np.float32))], dev); b['zt'] = torch.tensor(z, device=dev)[None]
            with torch.no_grad(), torch.autocast(dev, dtype=AMP, enabled=dev == 'cuda'): v = fl(b).float()[0].cpu().numpy()
            assert np.isfinite(v).all(); return v
        for n, key in enumerate(lk, 1):
            W = win(key); c = W['c']; z, k = c['z'], c['k']; idx, tg, w, ok = W['idx'], W['tg'], W['w'], W['ok']
            if c.get('scn') is None:
                sc = Scan({q: z[q] for q in ('idx', 'feat', 'shell', 'seg', 'segpos', 'skel')}, k['tok'].astype(np.float32), mean, std, I['scans'][key.split('|')[0]], len(segs))
                sc.feat = np.ascontiguousarray(sc.feat[:, :FD]); c['scn'] = sc; c['look'] = {tuple(a): i for i, a in enumerate(sc.idx)}
                if DEP is not None:                                                    # plan v9 A11, as t3_flow_job.add_depth
                    from scipy.spatial import cKDTree
                    sid_ = key.split('|')[0]; sc.dep = DEP[sid_ + '|dep'].astype(np.float32); ft = DEP[sid_ + '|foot'].astype(np.float32)
                    kn = cKDTree(sc.cen).query(sc.skel[:, 1:4] / 10.0)[1] if len(sc.skel) else np.zeros(0, np.int64); sc.kdep = sc.dep[kn]
                    if DQ: sc.pos_b = ft; sc.skel_b = np.c_[ft[kn] * 10.0, sc.skel[:, 4:]].astype(np.float32)
            sc = c['scn']; ii = np.array([c['look'][tuple(a)] for a in idx]); cen = sc.cen[ii[0]]; dd = np.linalg.norm(sc.cen - cen, axis=1); ss = np.flatnonzero(sc.shell & (dd <= dd[ii].max())); z1 = sc.z1[ii]
            def dec(codes):
                g = c['grid'].copy(); ungroup_into(g, idx, codes); u = W['cut'](dgrid(g[W['box']])); return np.array([npieces(u, w), (u[ok] == tg[ok]).sum(), ok.sum()])
            ref += [dec(W['gen']), dec(z1 * std + mean), np.array([npieces(tg, w), ok.sum(), ok.sum()])]
            pos = {tuple(a): i for i, a in enumerate(idx)}; pa, pb = [], []                # 6-neighbours inside the window
            for i, a in enumerate(idx):
                for o in ((1, 0, 0), (0, 1, 0), (0, 0, 1)):
                    j = pos.get((a[0] + o[0], a[1] + o[1], a[2] + o[2]))
                    if j is not None: pa.append(i); pb.append(j)
            pa, pb = np.array(pa), np.array(pb); cos = lambda x: float(((x[pa] * x[pb]).sum(1) / (np.linalg.norm(x[pa], axis=1) * np.linalg.norm(x[pb], axis=1) + 1e-9)).mean())
            for t in LAD:
                z0 = rng.standard_normal(z1.shape).astype(np.float32); zt = (1 - t) * z0 + t * z1
                e = (zt + (1 - t) * fwd(sc, ii, ss, cen, zt, t)) - z1; a = (e * z0).sum() / (z0 * z0).sum(); r = e - a * z0   # error of the implied clean guess; its part along the input noise
                split[t].append([float((e ** 2).mean()), float(((a * z0) ** 2).mean() / (e ** 2).mean()), cos(r), cos(e)])
                zz = zt.copy()
                for kk in range(int(round(t * STEPS)), STEPS): zz = zz + fwd(sc, ii, ss, cen, zz, kk / STEPS) / STEPS
                res[t] += dec(zz * std + mean)
            # attention reach at t = 0.5, 256 query tokens, heads averaged
            z0 = rng.standard_normal(z1.shape).astype(np.float32); b = batch([(sc, ii, ss, cen, z0, np.full(len(ii), 0.5, np.float32))], dev)
            with torch.no_grad(), torch.autocast(dev, dtype=AMP, enabled=dev == 'cuda'):
                x = torch.cat([fl.zin(torch.cat([b['zt'], b['ifeat']], -1) if fl.geo else b['zt']) + fl.temb(b['t']) + fl.place(b['pos'], b['seg'], b['segpos']) + fl.kind.weight[0], fl.fin(b['sfeat']) + fl.place(b['spos'], b['sseg'], b['ssegpos']) + fl.kind.weight[1],
                               fl.kin(b['skel']) + fl.seg(b['kseg']) + fl.kind.weight[2], (fl.src(b['src']) + fl.age(b['age']) + fl.sex(b['sex']) + fl.kind.weight[3])[:, None]], 1)
                N = len(ii); nq = min(256, N); qs = torch.tensor(rng.choice(N, nq, replace=False), device=dev); ti = torch.tensor(idx, device=dev).float(); dist = torch.cdist(ti[qs], ti); rows = []
                for L in fl.enc.layers:
                    Bq, Sq, dm = x.shape; H = L.self_attn.num_heads
                    q, kx, vx = F.linear(L.norm1(x), L.self_attn.in_proj_weight, L.self_attn.in_proj_bias).view(Bq, Sq, 3, H, dm // H).permute(2, 0, 3, 1, 4)
                    ai = torch.softmax((q[0][:, qs].float() @ kx[0].float().transpose(1, 2)) / (dm // H) ** 0.5, -1).mean(0)[:, :N]
                    rows.append([float(ai.sum(1).mean())] + [float((ai * ((dist > 0) & (dist <= r))).sum(1).mean()) for r in (1.01, 2.01, 4.01)] + [float(ai[torch.arange(nq), qs].mean())])
                    x = x + L.self_attn.out_proj(F.scaled_dot_product_attention(q, kx, vx).transpose(1, 2).reshape(Bq, Sq, dm)); x = x + L.linear2(F.gelu(L.linear1(L.norm2(x))))
                base = base + np.array([float(((dist > 0) & (dist <= r)).float().mean()) * N / Sq for r in (1.01, 2.01, 4.01)])
            reach = reach + np.array(rows)
            if n % 5 == 0 or n == 1: log('ladder', n, len(lk), {t: int(res[t][0] / n) for t in LAD})
        n = len(lk)
        put('ladder', dict(windows=n, run=RUN, steps=STEPS,
            ladder={('start at t=%.3f' % t): dict(pieces=round(res[t][0] / n, 1), agreement=round(float(res[t][1] / res[t][2]), 4)) for t in LAD},
            reference=dict(generator_saved=dict(pieces=round(ref[0][0] / n, 1), agreement=round(float(ref[0][1] / ref[0][2]), 4)), autoencoder=dict(pieces=round(ref[1][0] / n, 1), agreement=round(float(ref[1][1] / ref[1][2]), 4)), truth=dict(pieces=round(ref[2][0] / n, 1))),
            one_forward={('t=%.3f' % t): dict(zip(['clean_guess_mse', 'share_following_input_noise', 'neighbour_likeness_of_rest', 'neighbour_likeness_of_error'], np.mean(split[t], 0).round(4).tolist())) for t in LAD}))
        put('attention', dict(windows=n, run=RUN, t=0.5, columns=['on interior tokens', 'within 1 step', 'within 2 steps', 'within 4 steps', 'on itself'], per_layer=(reach / n).round(4).tolist(), share_of_tokens_within_1_2_4=(base / n).round(4).tolist()))
    log('done')

if __name__ == '__main__': main()
