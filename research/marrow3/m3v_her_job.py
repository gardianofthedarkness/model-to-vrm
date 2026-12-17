"""Generate her legs and whole held-out legs with a stored view-model checkpoint, lengthwise cuts first.
python m3v_her_job.py <repo>   env RUN, HELD (how many whole held-out legs)"""
import os, sys, json, numpy as np, torch
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__))); import m3_data as D, m3v_model as VM, m3v_gen as VG
from huggingface_hub import HfApi, snapshot_download, hf_hub_download
repo = sys.argv[1]; RUN = os.environ.get('RUN', 'v_leg'); tok = os.environ['HF_TOKEN']; api = HfApi(token=tok); W = '/content/m3h'; dev = 'cuda'
ck = torch.load(hf_hub_download(repo, 'm3_runs/%s/last.pt' % RUN, repo_type='dataset', token=tok), map_location=dev, weights_only=False)   # our own checkpoint; its log holds numpy numbers
model = VM.ViewModel(detail=ck['cfg'].get('detail', 0)).to(dev); model.load_state_dict(ck['ema']); model.eval(); tone = D.Tone(ck['tone']); G = ck['cfg']['guides']
snapshot_download(repo, repo_type='dataset', token=tok, local_dir=W, allow_patterns=['m3_her/elf0.*'] + ['m3_legs_v1/%s.*' % i for i in ck['held']])
for d, ids in (('m3_her', ['elf0']), ('m3_legs_v1', ck['held'])):
    os.makedirs('%s/npy_%s' % (W, d), exist_ok=True)
    for i in ids:
        if os.path.exists('%s/%s/%s.json' % (W, d, i)): os.replace('%s/%s/%s.json' % (W, d, i), '%s/npy_%s/%s.json' % (W, d, i))
    D.unpack('%s/%s' % (W, d), '%s/npy_%s' % (W, d))
her = D.legs_of(W + '/npy_m3_her'); held = D.legs_of(W + '/npy_m3_legs_v1'); n3 = lambda l: sum(e[0] == 3 for e in l.chain)
whole = sorted(held, key=lambda l: (-n3(l), l.pid))[:int(os.environ.get('HELD', 2))]; os.makedirs(W + '/out', exist_ok=True)
print('step', ck['step'], 'her', [(l.side, len(l.chain)) for l in her], 'held-out', [(l.pid, l.side, len(l.chain)) for l in whole], flush=True)
for tag, leg in [('her', l) for l in her] + [('held', l) for l in whole]:
    o = VG.gen_leg(model, tone, leg, dev, use_guides=G)
    np.savez_compressed('%s/out/%s_%s_%s.npz' % (W, tag, leg.pid, leg.side), place=np.array([e[1] for e in leg.chain], np.float32), names=np.array(o.get('guide_names', [])),
                        **{k: (np.round(v).astype(np.int16) if k != 'seg' else v) for k, v in o.items() if isinstance(v, np.ndarray)})
    print('generated', tag, leg.pid, leg.side, flush=True)
api.upload_folder(folder_path=W + '/out', path_in_repo='m3_runs/%s/gen_%06d' % (RUN, ck['step']), repo_id=repo, repo_type='dataset', commit_message='generated legs'); print('done her', ck['step'], flush=True)
