"""Hunyuan3D-Paint 2.1 (open, multi-view PBR texture diffusion) on the elf's own mesh, front photo as the reference.

A test of the industry route for the repair-anyface texture work: all views generated together, albedo without baked
light, then baked into a fresh UV atlas and inpainted - against our separate pieces + delight afterwards.
args: <repo>. Reads <repo>/elf/hy21paint/input/{elf_150k.glb, front.png}; writes <repo>/elf/hy21paint/<TAG>/<run>/
(textured_mesh.obj + albedo/metallic-roughness textures, timings, log). Uploads after each run.
env: TAG (default try1), RUNS (comma list of <views>x<resolution>, default 6x512,9x768 - the README's range).
Needs about 21 GB VRAM (README) - L4 or larger, not T4.
"""
import os, sys, json, time, subprocess, types, traceback, glob, shutil
t0 = time.time()
def log(*a): print('TS %5.0fs' % (time.time() - t0), *a, flush=True)
repo = sys.argv[1]; TAG = os.environ.get('TAG', 'try1'); RUNS = os.environ.get('RUNS', '6x512,9x768').split(',')
sh = lambda c, **k: subprocess.run(c, shell=True, check=True, **k)
R = '/content/hy21'
if not os.path.isdir(R): sh(f'git clone -q --depth 1 https://github.com/Tencent-Hunyuan/Hunyuan3D-2.1 {R}')
# Only what the paint stage imports, at the README's pins where they matter (diffusers/transformers internals); the
# rest at versions that install on Colab's Python. huggingface_hub<1 because transformers 4.46 needs it.
sh('pip -q install diffusers==0.30.0 transformers==4.46.0 accelerate==1.1.1 "huggingface_hub==0.30.2" omegaconf einops '
   'pytorch-lightning==1.9.5 trimesh pymeshlab pygltflib xatlas opencv-python-headless pybind11 ninja timm')
sh('pip -q install --no-build-isolation basicsr==1.4.2 realesrgan==0.3.0')
log('packages')
P = f'{R}/hy3dpaint'
sh('pip -q install --no-build-isolation -e .', cwd=f'{P}/custom_rasterizer')
sh('bash compile_mesh_painter.sh', cwd=f'{P}/DifferentiableRenderer')
os.makedirs(f'{P}/ckpt', exist_ok=True)
if not os.path.isfile(f'{P}/ckpt/RealESRGAN_x4plus.pth'):
    sh(f'wget -q https://github.com/xinntao/Real-ESRGAN/releases/download/v0.1.0/RealESRGAN_x4plus.pth -P {P}/ckpt')
log('built')
# The pipeline module imports bpy only for its OBJ -> GLB converter; bpy has no build for this Python. Stub it and keep
# the OBJ (we convert locally).
sys.modules['bpy'] = types.ModuleType('bpy')
sys.path.insert(0, P); os.chdir(R)
try:
    from utils.torchvision_fix import apply_fix; apply_fix()
except Exception as e: log('torchvision fix', type(e).__name__, e)
import torch
from PIL import Image
from huggingface_hub import hf_hub_download, HfApi
from textureGenPipeline import Hunyuan3DPaintPipeline, Hunyuan3DPaintConfig
api = HfApi()
inp = {k: hf_hub_download(repo, f'elf/hy21paint/input/{k}', repo_type='dataset', local_dir='/content/in') for k in ('elf_150k.glb', 'front.png')}
gpu = torch.cuda.get_device_name(0); log('gpu', gpu, round(torch.cuda.get_device_properties(0).total_memory / 1e9, 1), 'GB')
for run in RUNS:
    nv, res = map(int, run.split('x')); out = f'/content/out/{TAG}/{run}'; os.makedirs(out, exist_ok=True)
    info = {'gpu': gpu, 'views': nv, 'resolution': res, 'mesh': 'elf_150k.glb', 'reference': 'front.png'}
    try:
        torch.cuda.empty_cache(); torch.cuda.reset_peak_memory_stats(); t = time.time()
        c = Hunyuan3DPaintConfig(nv, res)
        c.multiview_cfg_path = f'{P}/cfgs/hunyuan-paint-pbr.yaml'; c.realesrgan_ckpt_path = f'{P}/ckpt/RealESRGAN_x4plus.pth'
        pipe = Hunyuan3DPaintPipeline(c); info['load_s'] = round(time.time() - t, 1); t = time.time()
        shutil.copy(inp['elf_150k.glb'], f'{out}/mesh.glb')
        pipe(mesh_path=f'{out}/mesh.glb', image_path=Image.open(inp['front.png']).convert('RGB'),
             output_mesh_path=f'{out}/textured_mesh.obj', use_remesh=False, save_glb=False)
        info.update(paint_s=round(time.time() - t, 1), peak_vram_gb=round(torch.cuda.max_memory_allocated() / 1e9, 2), ok=True)
        os.remove(f'{out}/mesh.glb'); del pipe
    except Exception as e:
        info.update(ok=False, error=f'{type(e).__name__}: {e}', trace=traceback.format_exc()[-3000:])
    log(run, json.dumps({k: v for k, v in info.items() if k != 'trace'}))
    json.dump(info, open(f'{out}/info.json', 'w'), indent=1)
    for a in range(5):
        try: api.upload_folder(folder_path=out, path_in_repo=f'elf/hy21paint/{TAG}/{run}', repo_id=repo, repo_type='dataset', commit_message=f'hy21 paint {TAG} {run}'); break
        except Exception as e: log('upload retry', a, type(e).__name__); time.sleep(60)
    torch.cuda.empty_cache()
log('SUMMARY done', glob.glob('/content/out/*/*/info.json'))
