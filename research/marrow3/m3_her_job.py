"""Generate her legs with a stored checkpoint. python m3_her_job.py <repo>   env RUN, SEEDS"""
import os, sys, json, numpy as np, torch
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__))); import m3_data as D, m3_model as M, m3_gen as G
from huggingface_hub import HfApi, snapshot_download, hf_hub_download
repo = sys.argv[1]; RUN = os.environ.get('RUN', 's2_leg'); tok = os.environ['HF_TOKEN']; api = HfApi(token=tok); W = '/content/m3h'; dev = 'cuda'
snapshot_download(repo, repo_type='dataset', token=tok, local_dir=W, allow_patterns=['m3_her/elf0.*']); os.makedirs(W + '/npy', exist_ok=True); os.makedirs(W + '/out', exist_ok=True)
os.replace(W + '/m3_her/elf0.json', W + '/npy/elf0.json'); D.unpack(W + '/m3_her', W + '/npy')
ck = torch.load(hf_hub_download(repo, 'm3_runs/%s/last.pt' % RUN, repo_type='dataset', token=tok), map_location=dev)
model = M.SectionModel(patch=ck['cfg']['patch'], d=ck['cfg']['d'], depth=ck['cfg']['depth'], heads=ck['cfg']['d'] // 64, frames=ck['cfg'].get('frames', False)).to(dev); model.load_state_dict(ck['ema']); model.eval()
tone = D.Tone(ck['tone']); legs = D.legs_of(W + '/npy'); ds = D.Windows(legs, tone); print('step', ck['step'], 'legs', [(l.side, len(l.chain)) for l in legs], flush=True)
for leg in legs:
    for seed in range(int(os.environ.get('SEEDS', 1))):
        gen, real, mask = G.gen_leg(model, ds, leg, dev, seed=seed); hu = tone.inv(gen); hu[mask == 0] = -1024
        np.savez_compressed('%s/out/her_%s_s%d.npz' % (W, leg.side, seed), hu=np.round(hu).astype(np.int16), seg=np.array([e[0] for e in leg.chain]), place=np.array([e[1] for e in leg.chain], np.float32))
        print('generated', leg.side, seed, flush=True)
api.upload_folder(folder_path=W + '/out', path_in_repo='m3_runs/%s/her_%06d' % (RUN, ck['step']), repo_id=repo, repo_type='dataset', commit_message='her legs'); print('done her', ck['step'], flush=True)
