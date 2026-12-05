"""TOPOS (Xiong et al. 2026, MIT; github.com/ymxbj/TOPOS): single portrait -> MetaHuman-topology head mesh + UV texture.

Test of the repair-anyface face-replacement direction on the elf: does a head generated from the photo alone keep her face?
args: <repo>. Reads <repo>/elf/topos/input/*.png (portraits already in TOPOS's own framing, made by topos_crop.py);
writes <repo>/elf/topos/<TAG>/: per input the cut-out RGBA (BiRefNet), meshes per seed (obj), the texture, a textured
GLB per seed (MetaHuman template UVs), timings and log. Uploads after each stage.
env: TAG (default try1), SEEDS (default 0,1,2), TEXTURE (1; 0 = geometry only).
GPU: the texture stage is Qwen-Image-Edit-2511 (20B) + a LoRA in bf16: A100 80 GB / H100.
"""
import os, sys, json, time, subprocess, glob, shutil, traceback
t0 = time.time()
def log(*a): print('TS %5.0fs' % (time.time() - t0), *a, flush=True)
repo = sys.argv[1]; TAG = os.environ.get('TAG', 'try1'); SEEDS = [int(s) for s in os.environ.get('SEEDS', '0,1,2').split(',')]
sh = lambda c, **k: subprocess.run(c, shell=True, check=True, **k)
R = '/content/topos'; OUT = f'/content/out/{TAG}'; os.makedirs(OUT, exist_ok=True)
from huggingface_hub import HfApi, hf_hub_download, snapshot_download
api = HfApi()
def up(msg):
    for a in range(5):
        try: api.upload_folder(folder_path=OUT, path_in_repo=f'elf/topos/{TAG}', repo_id=repo, repo_type='dataset', commit_message=f'topos {TAG} {msg}'); return
        except Exception as e: log('upload retry', a, type(e).__name__, str(e)[:300]); time.sleep(20)
info = {'tag': TAG, 'seeds': SEEDS}
try:
    if not os.path.isdir(R): sh(f'git clone -q --depth 1 https://github.com/ymxbj/TOPOS {R}')
    # the texture script loads the 20B pipeline in float32 on the CPU first (~100 GB RAM); load it in bf16 instead
    s = open(f'{R}/TOPOS-Texture.py').read().replace('QwenImageEditPlusPipeline.from_pretrained(model_path)',
                                                       'QwenImageEditPlusPipeline.from_pretrained(model_path, torch_dtype=dtype)')
    # on a card smaller than the 20B transformer in bf16 (~41 GB), stream weights from CPU RAM layer by layer instead
    import torch as _t
    if _t.cuda.get_device_properties(0).total_memory < 60e9:
        s = s.replace('    pipe.to(device)\n', '    pipe.enable_sequential_cpu_offload()\n')
    open(f'{R}/TOPOS-Texture.py', 'w').write(s)
    sh('pip -q install easydict yacs plyfile trimesh torch_geometric gdown timm kornia')
    # the texture stage's pins (transformers 4.56 needs huggingface_hub < 1) would swap the hub library under this
    # running process and break its uploads; install them only when the texture stage runs
    if os.environ.get('TEXTURE', '1') == '1': sh('pip -q install "diffusers==0.37.0" "transformers==4.56.2" "peft==0.17.0"')
    log('packages')
    C = f'{R}/pretrained_ckpt'; os.makedirs(C, exist_ok=True)
    if not os.path.isfile(f'{C}/dinov2_vitl14_reg4_pretrain.pth'):
        sh(f'wget -q -O {C}/dinov2_vitl14_reg4_pretrain.pth https://dl.fbaipublicfiles.com/dinov2/dinov2_vitl14/dinov2_vitl14_reg4_pretrain.pth')
        sh(f'git clone -q --depth 1 https://github.com/facebookresearch/dinov2.git {C}/facebookresearch_dinov2_main')
    # the authors' Google Drive copies hit Drive's download quota; a copy of the released (MIT) weights is kept in the
    # private repo under models/topos/, Drive is only the fallback
    have = set(api.list_repo_files(repo, repo_type='dataset'))
    need = ['TOPOS-VAE.model.pth', 'TOPOS-DiT.model.pth'] + (['TOPOS-Texture.zip'] if os.environ.get('TEXTURE', '1') == '1' else [])
    for gid, name in (('1yEQIHQAXomgNVJ8chkuNc34RgF5rotoJ', 'TOPOS-VAE.model.pth'), ('1VwiVdPYXJM4gnPbwo8SGCI4og2G1zeul', 'TOPOS-DiT.model.pth'),
                      ('16JhWYqLddYLLN95mfsJGMhw4DN6_n7Hv', 'TOPOS-Texture.zip')):
        if name not in need or os.path.isfile(f'{C}/{name}'): continue
        if f'models/topos/{name}' in have: shutil.copy(hf_hub_download(repo, f'models/topos/{name}', repo_type='dataset'), f'{C}/{name}')
        else: sh(f'gdown -q {gid} -O {C}/{name}')
    if 'TOPOS-Texture.zip' in need and not os.path.isdir(f'{C}/TOPOS-Texture'): sh(f'unzip -q -o {C}/TOPOS-Texture.zip -d {C}/')
    log('topos weights')
    # inputs, cut out with BiRefNet (TOPOS takes RGBA and multiplies by alpha -> black background, as its example)
    ins = sorted(f for f in api.list_repo_files(repo, repo_type='dataset') if f.startswith('elf/topos/input/') and f.endswith('.png'))
    os.makedirs(f'{OUT}/input', exist_ok=True)
    import torch, numpy as np
    from PIL import Image
    from torchvision import transforms
    try:
        from transformers import AutoModelForImageSegmentation
        bir = AutoModelForImageSegmentation.from_pretrained('ZhengPeng7/BiRefNet', trust_remote_code=True).cuda().float().eval()
    except Exception as e:
        bir = None; info['cutout'] = f'BiRefNet unavailable ({type(e).__name__}: {str(e)[:200]}); picture used as is'; log(info['cutout'])
    tf = transforms.Compose([transforms.Resize((1024, 1024)), transforms.ToTensor(), transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225])])
    rgba = []
    for f in ins:
        p = hf_hub_download(repo, f, repo_type='dataset', local_dir='/content/in'); im = Image.open(p).convert('RGB')
        q = f'{OUT}/input/{os.path.basename(f)}'
        if bir is None: im.save(q); im.save(q.replace('.png', '_onblack.png')); rgba.append(q); continue
        with torch.no_grad(): a = bir(tf(im)[None].cuda())[-1].sigmoid()[0, 0].float().cpu()
        a = transforms.functional.to_pil_image(a).resize(im.size); o = im.copy(); o.putalpha(a)
        o.save(q); rgba.append(q)
        Image.composite(im, Image.new('RGB', im.size), a).save(q.replace('.png', '_onblack.png'))
    del bir; torch.cuda.empty_cache(); log('inputs', rgba); up('inputs')
    # geometry: TOPOS-DiT per input and seed
    os.chdir(R); os.environ.setdefault('ATTN_BACKEND', 'sdpa')
    for q in rgba:
        t = time.time()
        sh(f'python3 train_dit.py --config configs/dit_test.yaml DATA.test.test_image_path {q} DATA.test.seeds "[{",".join(map(str, SEEDS))}]"')
        info[f'dit_s_{os.path.basename(q)}'] = round(time.time() - t, 1)
    os.makedirs(f'{OUT}/mesh', exist_ok=True)
    for m in glob.glob(f'{R}/logs/dit/results/pred_mesh/*.obj'): shutil.copy(m, f'{OUT}/mesh/')
    log('meshes', os.listdir(f'{OUT}/mesh')); up('geometry')
    if os.environ.get('TEXTURE', '1') == '1':
        os.makedirs(f'{OUT}/texture', exist_ok=True)
        if not os.path.isdir(f'{C}/Qwen-Image-Edit-2511'):
            snapshot_download('Qwen/Qwen-Image-Edit-2511', local_dir=f'{C}/Qwen-Image-Edit-2511')
        log('qwen downloaded')
        for q in rgba:
            t = time.time(); qb = q.replace('.png', '_onblack.png')
            sh(f'python3 TOPOS-Texture.py --image_path {qb}')
            side = Image.open(f'{R}/logs/Texture/{os.path.basename(qb)}'); w = side.size[0] // 2
            side.crop((0, 0, w, side.size[1])).save(f'{OUT}/texture/{os.path.basename(q)}')
            info[f'texture_s_{os.path.basename(q)}'] = round(time.time() - t, 1)
        # textured GLBs: each predicted mesh (template topology) with the template's UVs and the texture
        import trimesh
        nv, vt, fc = 0, [], []                                            # template: v/vt per face corner, as written
        for l in open(f'{R}/data/template.obj'):
            s = l.split()
            if not s: continue
            if s[0] == 'v': nv += 1
            elif s[0] == 'vt': vt.append([float(s[1]), float(s[2])])
            elif s[0] == 'f':
                c = [(int(x.split('/')[0]) - 1, int(x.split('/')[1]) - 1) for x in s[1:]]
                fc += [(c[0], c[i], c[i + 1]) for i in range(1, len(c) - 1)]
        pairs = sorted({p for f in fc for p in f}); pid = {p: i for i, p in enumerate(pairs)}
        F = np.array([[pid[p] for p in f] for f in fc]); vi = np.array([p[0] for p in pairs]); UV = np.array(vt)[[p[1] for p in pairs]]
        for m in sorted(glob.glob(f'{OUT}/mesh/*.obj')):
            pm = trimesh.load(m, process=False, maintain_order=True); base = os.path.basename(m).split('_seed')[0].replace('_pred.obj', '')
            tex = Image.open(f'{OUT}/texture/{base}.png') if os.path.isfile(f'{OUT}/texture/{base}.png') else None
            if tex is None or len(pm.vertices) != nv: log('no glb for', m, len(pm.vertices), nv); continue
            g = trimesh.Trimesh(np.asarray(pm.vertices)[vi], F, visual=trimesh.visual.TextureVisuals(uv=UV, image=tex), process=False)
            g.export(m.replace('.obj', '.glb'))
        log('textured'); up('texture')
    info['ok'] = True; info['gpu'] = torch.cuda.get_device_name(0)
except Exception as e:
    info.update(ok=False, error=f'{type(e).__name__}: {e}', trace=traceback.format_exc()[-3000:]); log('FAILED', info['error'])
info['total_s'] = round(time.time() - t0, 1); json.dump(info, open(f'{OUT}/info.json', 'w'), indent=1); up('info')
log('SUMMARY', json.dumps({k: v for k, v in info.items() if k != 'trace'}))
