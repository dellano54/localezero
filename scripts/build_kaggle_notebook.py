"""Build LocaleZero-Kaggle.ipynb: Part 1 online cache, Part 2 offline GPU run, Part 3 online scoring."""
from pathlib import Path
import nbformat as nb

ROOT = Path(__file__).resolve().parent.parent

SETUP = r'''from pathlib import Path
import os, sys, json, shutil, zipfile, hashlib, subprocess

BASE = Path('/kaggle/working/localezero')
CACHE = BASE / 'cache'
WHEELS = CACHE / 'wheels'
MODELS = CACHE / 'models'
OPTIONAL = CACHE / 'optional-kernels'
for d in (BASE, CACHE, WHEELS, MODELS):
    d.mkdir(parents=True, exist_ok=True)

# The bundle can arrive either as a zip (manual upload) or auto-extracted by Kaggle.
def has_adapters(p: Path) -> bool:
    # Kaggle auto-extracts nested zips, so adapters may be a folder instead of a zip.
    ad = p / 'adapters'
    return ((ad / 'IFMTBench-adapters.zip').exists()
            or (ad / 'IFMTBench-adapters' / 'V3.1' / 'adapter_config.json').exists()
            or (ad / 'IFMTBench-adapters' / 'V4' / 'adapter_config.json').exists()
            or (ad / 'LocaleZero-V5.zip').exists()
            or (ad / 'LocaleZero-V5' / 'adapter_config.json').exists())

def is_bundle_root(p: Path) -> bool:
    return ((p / 'scripts' / 'run_bench_gpu.py').exists()
            and has_adapters(p)
            and (p / 'data' / 'test.jsonl').exists())

def has_optional_kernels(p: Path) -> bool:
    return ((p / 'install_optional_kernels.py').exists()
            and bool(list(p.glob('flash_linear_attention-*.whl'))))

EXTRA_ROOTS = [
    Path('/kaggle/input/datasets/machinet5/adation-adapter-benchmarking'),
]
roots = []
for r in (Path('/kaggle/input'), Path('/kaggle/working'), *EXTRA_ROOTS):
    if r.exists() and r not in roots:
        roots.append(r)

bundle_zip = None
bundle_dir = None
# Fast path: the dataset root itself is the bundle folder (Kaggle auto-extraction).
for root in roots:
    if is_bundle_root(root):
        bundle_dir = root
        break
    if (root / 'LocaleZero-Kaggle-input.zip').exists():
        bundle_zip = root / 'LocaleZero-Kaggle-input.zip'
        break

for root in ([] if (bundle_zip or bundle_dir) else roots):
    for p in root.rglob('LocaleZero-Kaggle-input.zip'):
        if BASE in p.parents:
            continue
        bundle_zip = p
        break
    if bundle_zip:
        break
    for p in root.rglob('run_bench_gpu.py'):
        if BASE in p.parents:
            continue
        d = p.parent.parent
        if is_bundle_root(d):
            bundle_dir = d
            break
    if bundle_dir:
        break

assert bundle_zip or bundle_dir, (
    "LocaleZero-Kaggle-input.zip (or its auto-extracted folder) was not found. "
    "Add it as a Kaggle Dataset input (Notebook -> Input -> Upload). Expected either "
    "a zip named LocaleZero-Kaggle-input.zip or a folder containing scripts/, adapters/, data/."
)
if bundle_zip:
    print('bundle zip:', bundle_zip, round(bundle_zip.stat().st_size / 1e6, 1), 'MB')
    with zipfile.ZipFile(bundle_zip) as z:
        z.extractall(BASE)
else:
    print('bundle folder (auto-extracted by Kaggle):', bundle_dir)
    for name in ('scripts', 'data', 'adapters'):
        src = bundle_dir / name
        if src.exists():
            shutil.copytree(src, BASE / name, dirs_exist_ok=True)
    for name in ('LocaleZero-Kaggle.ipynb', 'README-KAGGLE.txt'):
        if (bundle_dir / name).exists():
            shutil.copy2(bundle_dir / name, BASE / name)

required = [
    'scripts/run_bench_gpu.py', 'scripts/score_official.py',
    'data/test.jsonl', 'data/v3-holdout.jsonl', 'data/spanish.json',
]
for rel in required:
    assert (BASE / rel).exists(), f'missing from bundle: {rel}'
assert has_adapters(BASE), 'missing adapters (zip or auto-extracted folder)'

# Optional fast-path kernels. They usually sit next to the bundle in the same Kaggle
# dataset (auto-extracted to LocaleZero-optional-kernels/) or as the uploaded zip.
opt_dir = None
opt_zip = None
for root in roots:
    cand = root / 'LocaleZero-optional-kernels'
    if has_optional_kernels(cand):
        opt_dir = cand
        break
    cand = root / 'LocaleZero-optional-kernels.zip'
    if cand.exists():
        opt_zip = cand
        break
if not (opt_dir or opt_zip):
    for root in roots:
        for p in root.rglob('install_optional_kernels.py'):
            if BASE in p.parents:
                continue
            if has_optional_kernels(p.parent):
                opt_dir = p.parent
                break
        if opt_dir:
            break
        for p in root.rglob('LocaleZero-optional-kernels.zip'):
            if BASE in p.parents:
                continue
            opt_zip = p
            break
        if opt_zip:
            break
if opt_dir:
    shutil.copytree(opt_dir, OPTIONAL, dirs_exist_ok=True)
    print('optional kernels copied from', opt_dir)
elif opt_zip:
    with zipfile.ZipFile(opt_zip) as z:
        z.extractall(OPTIONAL)
    print('optional kernels extracted from', opt_zip)
else:
    print('optional kernels: not attached (the fast-path cell will be skipped; fallback is fine)')

print('bundle extracted to', BASE)
print('adapters in bundle:', sorted(p.name for p in (BASE / 'adapters').glob('*')))
print('optional kernels:', sorted(p.name for p in OPTIONAL.glob('*')) if OPTIONAL.exists() else 'none')
'''

WHEELS = r'''# Download every Python wheel needed offline (torch is NOT downloaded: the GPU
# image already ships a CUDA-enabled torch; we only cache the HF stack + judge deps).
WHEEL_REQS = [
    'transformers==5.14.1', 'safetensors', 'tokenizers', 'huggingface_hub',
    'tqdm', 'requests', 'python-dotenv', 'wheel',
]
cmd = [sys.executable, '-m', 'pip', 'download', '--dest', str(WHEELS),
       '--only-binary=:all:', *WHEEL_REQS]
print(' '.join(cmd))
subprocess.check_call(cmd)
wheels = sorted(WHEELS.glob('*.whl'))
assert wheels, 'no wheels were downloaded'
print(len(wheels), 'wheels cached:')
for w in wheels:
    print('  ', w.name, round(w.stat().st_size / 1e6, 2), 'MB')
# Exact pinned requirements derived from the wheelhouse (safe for offline install).
lines = []
for w in wheels:
    parts = w.name[:-4].split('-')
    lines.append(f'{parts[0]}=={parts[1]}')
req_path = CACHE / 'requirements-offline.txt'
req_path.write_text('\n'.join(sorted(set(lines))) + '\n', encoding='utf-8')
print('wrote', req_path)
'''

MODEL = r'''# Download the base model snapshot into /kaggle/working (offline-safe local directory).
from huggingface_hub import snapshot_download

MODEL_REPO = 'Qwen/Qwen3.5-2B'
MODEL_REV = '15852e8c16360a2fea060d615a32b45270f8a8fc'
MODEL_DIR = MODELS / 'Qwen3.5-2B'
snapshot_download(
    repo_id=MODEL_REPO,
    revision=MODEL_REV,
    local_dir=str(MODEL_DIR),
    ignore_patterns=['*.gguf', '*.bin', '*.h5', '*.msgpack', '*.onnx', '*.pt', 'original/*'],
)
# Kaggle's image may implement local_dir with symlinks into /root/.cache. Dereference
# them so the snapshot still works after moving to an offline GPU session/container.
for p in list(MODEL_DIR.rglob('*')):
    if p.is_symlink():
        target = p.resolve(strict=True)
        tmp = p.with_name(p.name + '.deref')
        shutil.copy2(target, tmp)
        os.replace(tmp, p)
        print('materialised symlink:', p.name)

files = sorted(p for p in MODEL_DIR.rglob('*') if p.is_file())
total = sum(p.stat().st_size for p in files)
print(f'{MODEL_DIR}: {len(files)} files, {total / 1e9:.2f} GB')
names = {p.name for p in files}
weights = [p for p in files if p.name.endswith('.safetensors')]
assert weights, 'no safetensors weights downloaded'
assert sum(p.stat().st_size for p in weights) > 4_000_000_000, 'safetensors weights look incomplete'
assert not any(p.is_symlink() for p in files), 'model snapshot still contains symlinks'
assert any('tokenizer' in n or n in ('vocab.json', 'merges.txt') for n in names), 'no tokenizer files downloaded'
print([p.name for p in MODEL_DIR.iterdir() if p.is_file()][:20])
'''

OFFICIAL = r'''# Download the pinned official IFMTBench evaluator + both test splits (code and data only).
import requests, tarfile

IFMT_COMMIT = 'b3e25e3d3cee691e1ae5e3a52ff2ac9f06d40e0b'
ARCHIVE_URL = f'https://codeload.github.com/Tencent-Hunyuan/Hy-MT2/tar.gz/{IFMT_COMMIT}'
OFFICIAL = BASE / 'IFMTBench'
OFFICIAL_REQUIRED = [
    'run_eval.py', 'config.py', 'eval/scoring.py', 'eval/llm_judge.py',
    'eval/rule_validators.py', 'data/test_single_constraint.jsonl',
    'data/test_multi_constraint.jsonl',
]
if not all((OFFICIAL / f).exists() for f in OFFICIAL_REQUIRED):
    tarball = CACHE / f'Hy-MT2-{IFMT_COMMIT[:7]}.tar.gz'
    if not tarball.exists():
        print('downloading', ARCHIVE_URL)
        with requests.get(ARCHIVE_URL, stream=True, timeout=900) as r:
            r.raise_for_status()
            with open(tarball, 'wb') as f:
                for chunk in r.iter_content(1 << 20):
                    f.write(chunk)
        print('archive size', round(tarball.stat().st_size / 1e6, 1), 'MB')
    OFFICIAL.mkdir(parents=True, exist_ok=True)
    prefix = f'Hy-MT2-{IFMT_COMMIT}/IFMTBench/'
    with tarfile.open(tarball, 'r:gz') as tar:
        for member in tar:
            if not member.name.startswith(prefix) or not member.isfile():
                continue
            rel = member.name[len(prefix):]
            target = OFFICIAL / rel
            target.parent.mkdir(parents=True, exist_ok=True)
            src = tar.extractfile(member)
            if src is None:
                continue
            with src, open(target, 'wb') as dst:
                shutil.copyfileobj(src, dst)
    print('extracted IFMTBench to', OFFICIAL)
for f in OFFICIAL_REQUIRED:
    assert (OFFICIAL / f).exists(), f'missing after download: {f}'
rows_single = sum(1 for _ in open(OFFICIAL / 'data/test_single_constraint.jsonl', encoding='utf-8'))
rows_multi = sum(1 for _ in open(OFFICIAL / 'data/test_multi_constraint.jsonl', encoding='utf-8'))
assert rows_single == 4506 and rows_multi == 2838, (rows_single, rows_multi)
print('IFMTBench ready:', rows_single, 'single +', rows_multi, 'multi rows')
'''

MANIFEST = r'''# Verify adapters and write the cache manifest. Copy this manifest with the results.
ad_root = BASE / 'adapters'
zipfile_ad = ad_root / 'IFMTBench-adapters.zip'
if zipfile_ad.exists():
    with zipfile.ZipFile(zipfile_ad) as z:
        names = set(z.namelist())
    for label in ('V3.1', 'V4'):
        assert f'{label}/adapter_config.json' in names and f'{label}/adapter_model.safetensors' in names, label
else:
    for label in ('V3.1', 'V4'):
        d = ad_root / 'IFMTBench-adapters' / label
        assert (d / 'adapter_config.json').exists() and (d / 'adapter_model.safetensors').exists(), label
print('verified adapters: V3.1, V4')
print('V5 adapter present:', (ad_root / 'LocaleZero-V5.zip').exists() or (ad_root / 'LocaleZero-V5' / 'adapter_config.json').exists())

manifest = {}
for p in sorted(BASE.rglob('*')):
    if not p.is_file() or p.name in ('cache_manifest.json', 'LocaleZero-Kaggle-input.zip'):
        continue
    rel = str(p.relative_to(BASE)).replace('\\', '/')
    if rel.startswith('runs/') or rel.startswith('bundle/'):
        continue
    rec = {'bytes': p.stat().st_size}
    if p.stat().st_size < 50 * 1024 * 1024:
        rec['sha256'] = hashlib.sha256(p.read_bytes()).hexdigest()
    manifest[rel] = rec
(BASE / 'cache_manifest.json').write_text(json.dumps(manifest, indent=2), encoding='utf-8')
usage = shutil.disk_usage('/kaggle/working')
print(f'/kaggle/working free: {usage.free / 1e9:.1f} GB of {usage.total / 1e9:.1f} GB')
print('--- cached artifacts ---')
for rel, rec in manifest.items():
    if rel.startswith('cache/') or rel.startswith('adapters/') or rel in ('IFMTBench/run_eval.py', 'scripts/run_bench_gpu.py'):
        print(f"{rec['bytes'] / 1e6:9.2f} MB  {rel}")
print('\nPART 1 DONE: now switch to the offline GPU runtime (or keep the session if it is the same GPU box) and run Part 2.')
'''

OFFLINE_INSTALL = r'''# PART 2 - offline GPU runtime. No network calls are made anywhere below.
from pathlib import Path
import os, sys, json, subprocess

BASE = Path('/kaggle/working/localezero')
CACHE = BASE / 'cache'
WHEELS = CACHE / 'wheels'
MODELS = CACHE / 'models'
REQ = CACHE / 'requirements-offline.txt'

for k, v in {
    'HF_HUB_OFFLINE': '1', 'TRANSFORMERS_OFFLINE': '1', 'HF_DATASETS_OFFLINE': '1',
    'HF_HUB_DISABLE_TELEMETRY': '1', 'PIP_NO_INDEX': '1',
    'PIP_DISABLE_PIP_VERSION_CHECK': '1', 'TOKENIZERS_PARALLELISM': 'false',
}.items():
    os.environ[k] = v

assert REQ.exists(), 'Run Part 1 (online cache) first: requirements-offline.txt missing'
assert list(WHEELS.glob('*.whl')), 'Run Part 1 (online cache) first: wheelhouse missing'
assert (MODELS / 'Qwen3.5-2B').exists(), 'Run Part 1 (online cache) first: model snapshot missing'
assert (BASE / 'IFMTBench' / 'run_eval.py').exists(), 'Run Part 1 (online cache) first: IFMTBench missing'

print('installing wheels from local wheelhouse (no internet)...')
subprocess.check_call([sys.executable, '-m', 'pip', 'install', '--no-index',
                       '--find-links', str(WHEELS), '-r', str(REQ), '--quiet'])

import torch, transformers, safetensors
print('torch', torch.__version__, '| transformers', transformers.__version__, '| safetensors', safetensors.__version__)
assert torch.cuda.is_available(), 'Select a GPU accelerator in Kaggle: Settings -> Accelerator -> GPU (T4 x2 / P100 / L4 etc.)'
props = torch.cuda.get_device_properties(0)
print('GPU:', props.name, f'{props.total_memory / 1024 ** 3:.1f} GiB')
print('CUDA', torch.version.cuda)
'''

OPTIONAL_KERNELS = r'''# OPTIONAL: install the fast-path kernels (flash-linear-attention + causal-conv1d).
# Everything comes from cache/optional-kernels; nothing is downloaded. torch, CUDA and
# the selected GPU are never changed: installs use --no-deps and the torch/CUDA signature
# is asserted identical before and after. Safe to skip or rerun.
from pathlib import Path
import json, os, re, shutil, subprocess, sys, tarfile

OPT = CACHE / 'optional-kernels'
BUILD = OPT / 'build'
LOCAL_WHEELS = OPT / 'wheels'
PY = sys.executable

def kernel_flags():
    code = (
        "import json\n"
        "try:\n"
        "    from transformers.utils import import_utils as iu\n"
        "    f = lambda n: bool(getattr(iu, n, lambda: False)())\n"
        "    out = {'causal': f('is_causal_conv1d_available'), 'fla': f('is_flash_linear_attention_available')}\n"
        "except Exception as e:\n"
        "    out = {'error': f'{type(e).__name__}: {e}'}\n"
        "print(json.dumps(out))\n"
    )
    r = subprocess.run([PY, '-c', code], capture_output=True, text=True)
    lines = (r.stdout or '').strip().splitlines()
    try:
        return json.loads(lines[-1])
    except Exception:
        return {'error': ((r.stdout or '') + (r.stderr or '')).strip()[-600:]}

print('kernel flags before:', kernel_flags())

if not OPT.exists():
    print('optional-kernels folder is not attached; skipping. The PyTorch fallback stays active and results are valid.')
else:
    fla_wheels = sorted(OPT.glob('flash_linear_attention-*.whl')) + sorted(OPT.glob('fla_core-*.whl'))
    sdist = next(iter(sorted(OPT.glob('causal_conv1d-*.tar.gz'))), None)
    sdist_dir = None
    if sdist is None:
        # Kaggle also auto-extracts the nested .tar.gz into a folder.
        for d in sorted(OPT.glob('causal_conv1d-*')):
            if d.is_dir() and next(d.rglob('setup.py'), None) is not None:
                sdist_dir = d
                break
    if sdist is None and sdist_dir is None:
        # Or it may sit there as an archive without the .tar.gz suffix.
        for p in sorted(OPT.glob('causal_conv1d-*')):
            if p.is_file() and not p.name.endswith('.whl'):
                try:
                    with tarfile.open(p, 'r:*') as tar:
                        tar.getmembers()
                    sdist = p
                    break
                except Exception:
                    pass
    print('optional-kernels entries:', [p.name for p in sorted(OPT.glob('*'))])
    if not fla_wheels or (sdist is None and sdist_dir is None):
        print('optional-kernels folder is incomplete; skipping (fallback stays active).')
    else:
        fla_installed = False
        try:
            import torch
            sig = (torch.__version__, torch.version.cuda, torch.cuda.get_device_name(0))
            cc = torch.cuda.get_device_capability(0)
            arch = f'{cc[0]}.{cc[1]}'
            print('target GPU:', sig[2], '| compute capability', arch)
            print('causal-conv1d source:', sdist.name if sdist is not None else sdist_dir.name)

            subprocess.check_call([PY, '-m', 'pip', 'install', '--no-index', '--no-deps',
                                   '--disable-pip-version-check', '--quiet', *map(str, fla_wheels)])
            fla_installed = True
            print('installed flash-linear-attention:', [p.name for p in fla_wheels])

            LOCAL_WHEELS.mkdir(parents=True, exist_ok=True)
            built = sorted(LOCAL_WHEELS.glob('causal_conv1d-*.whl'))
            if not built:
                if BUILD.exists():
                    shutil.rmtree(BUILD)
                BUILD.mkdir(parents=True)
                if sdist is not None:
                    with tarfile.open(sdist, 'r:*') as tar:
                        tar.extractall(BUILD, filter='data')
                else:
                    shutil.copytree(sdist_dir, BUILD / 'src')
                setup_py = next(BUILD.rglob('setup.py'))
                src = setup_py.read_text(encoding='utf-8')
                # Prefer setuptools' bundled bdist_wheel: the separate "wheel" package
                # may not be installed, and we must not download it offline.
                src = src.replace(
                    'from wheel.bdist_wheel import bdist_wheel as _bdist_wheel',
                    'try:\n    from setuptools.command.bdist_wheel import bdist_wheel as _bdist_wheel\n'
                    'except ImportError:\n    from wheel.bdist_wheel import bdist_wheel as _bdist_wheel',
                )
                patched, n = re.subn(r'arch=compute_\d+,code=sm_\d+',
                                     f'arch=compute_{cc[0]}{cc[1]},code=sm_{cc[0]}{cc[1]}', src)
                if not n:
                    raise RuntimeError('could not find the gencode line in causal-conv1d setup.py')
                setup_py.write_text(patched, encoding='utf-8')
                env = os.environ.copy()
                env.update({'CAUSAL_CONV1D_FORCE_BUILD': 'TRUE', 'MAX_JOBS': '4',
                            'TORCH_CUDA_ARCH_LIST': arch, 'PIP_NO_INDEX': '1'})
                print('building causal-conv1d for sm_' + f'{cc[0]}{cc[1]}' + ' (a few minutes)...')
                subprocess.check_call([PY, '-m', 'pip', 'wheel', '--no-index', '--no-deps',
                                       '--no-build-isolation', '--disable-pip-version-check',
                                       '-w', str(LOCAL_WHEELS), str(setup_py.parent)], env=env)
                built = sorted(LOCAL_WHEELS.glob('causal_conv1d-*.whl'))
            if not built:
                raise RuntimeError('causal-conv1d wheel was not produced')
            subprocess.check_call([PY, '-m', 'pip', 'install', '--no-index', '--no-deps',
                                   '--disable-pip-version-check', '--quiet', str(built[-1])])
            print('installed causal-conv1d:', built[-1].name)

            import torch as torch_after
            assert (torch_after.__version__, torch_after.version.cuda,
                    torch_after.cuda.get_device_name(0)) == sig, 'torch/CUDA changed - stop here'
            after = kernel_flags()
            print('kernel flags after:', after)
            if after.get('causal') and after.get('fla'):
                print('FAST PATH ACTIVE: later run_bench_gpu.py subprocesses will use it.')
            else:
                print('Packages installed, but transformers did not report both flags; the PyTorch fallback remains in use.')
        except Exception as exc:
            if fla_installed:
                print('rolling back flash-linear-attention so the PyTorch fallback stays clean...')
                try:
                    subprocess.check_call([PY, '-m', 'pip', 'uninstall', '-y', '--quiet',
                                           'flash-linear-attention', 'fla-core'])
                except Exception:
                    pass
            print('OPTIONAL KERNELS FAILED:', type(exc).__name__, exc)
            print('Nothing else is affected: run the benchmark anyway, it uses the valid PyTorch fallback.')
'''

ADAPTER_SETUP = r'''# Build adapter arguments from what is present in /kaggle/working/localezero/adapters.
ADAPTER_ROOT = BASE / 'adapters'
ADAPTER_ZIP = ADAPTER_ROOT / 'IFMTBench-adapters.zip'
ADAPTERS = ['base=']
if ADAPTER_ZIP.exists():
    ADAPTERS += [f'V3.1={ADAPTER_ZIP}', f'V4={ADAPTER_ZIP}']
else:
    # Kaggle auto-extracted the nested zip into adapters/IFMTBench-adapters/V3.1 etc.
    for label in ('V3.1', 'V4'):
        d = ADAPTER_ROOT / 'IFMTBench-adapters' / label
        assert (d / 'adapter_config.json').exists(), f'missing adapter dir: {d}'
        ADAPTERS.append(f'{label}={d}')
v5_zip = ADAPTER_ROOT / 'LocaleZero-V5.zip'
v5_dir = ADAPTER_ROOT / 'LocaleZero-V5'
if v5_zip.exists():
    ADAPTERS.append(f'V5={v5_zip}')
elif (v5_dir / 'adapter_config.json').exists():
    ADAPTERS.append(f'V5={v5_dir}')
print('models to benchmark:', [a.split('=')[0] for a in ADAPTERS])

RUN_OUT = BASE / 'runs' / 'kaggle'
COMMON_RUN_ARGS = [
    sys.executable, str(BASE / 'scripts' / 'run_bench_gpu.py'),
    '--out', str(RUN_OUT),
    '--model', str(MODELS / 'Qwen3.5-2B'),
    '--adapters', *ADAPTERS,
    '--data-dir', str(BASE / 'data'),
    '--official-dir', str(BASE / 'IFMTBench' / 'data'),
]
# 8 keeps V5's quick numbers directly comparable to the base/V3.1/V4 quick run.
# The 95 GiB Blackwell is idle at batch 8; raise both freely (lower FULL_BATCH if OOM).
QUICK_BATCH = 8
FULL_BATCH = 16
print(' '.join(COMMON_RUN_ARGS))
'''

RUN_QUICK = r'''# Quick suite: local 96 + fresh 288 + Spanish 112 + official 84-prompt pilot.
# Resumable: rerunning skips every prompt already generated. Outputs are flushed per batch.
subprocess.check_call(COMMON_RUN_ARGS + [
    '--tasks', 'local', 'fresh', 'external', 'pilot',
    '--batch-size', str(QUICK_BATCH),
], cwd=str(BASE), env=os.environ.copy())
print('--- summary.json ---')
print((RUN_OUT / 'summary.json').read_text(encoding='utf-8'))
'''

RUN_FULL = r'''# Full official IFMTBench generation: 4,506 single + 2,838 multi rows for every adapter.
# This is the ONLY score comparable to the published leaderboard. It can take hours;
# if the Kaggle session stops, just rerun this cell - completed rows are kept on disk.
# Tip: lower --full-batch-size to 2 if you hit CUDA OOM on a T4.
subprocess.check_call(COMMON_RUN_ARGS + [
    '--tasks', 'full',
    '--full-batch-size', str(FULL_BATCH),
], cwd=str(BASE), env=os.environ.copy())
print('--- summary.json ---')
print((RUN_OUT / 'summary.json').read_text(encoding='utf-8'))
'''

PACKAGE = r'''# Package generated outputs for scoring / download.
runs_zip = BASE / 'localezero-kaggle-results.zip'
with zipfile.ZipFile(runs_zip, 'w', zipfile.ZIP_DEFLATED) as z:
    for p in sorted(RUN_OUT.rglob('*')):
        if p.is_file():
            z.write(p, p.relative_to(RUN_OUT.parent))
    if (BASE / 'cache_manifest.json').exists():
        z.write(BASE / 'cache_manifest.json', 'cache_manifest.json')
print('packaged', runs_zip, round(runs_zip.stat().st_size / 1e6, 2), 'MB')
if (RUN_OUT / 'summary.json').exists():
    print((RUN_OUT / 'summary.json').read_text(encoding='utf-8'))
'''

SCORE_SETUP = r'''# PART 3 - official IFMTBench scoring (needs internet, CPU is fine).
# Provide the Adaption API key as a Kaggle Secret named ADAPTION_API_KEY
# (Add-ons -> Secrets), or paste it when prompted; it is never written to disk.
from pathlib import Path
import os, sys, json, subprocess, zipfile
from getpass import getpass

BASE = Path('/kaggle/working/localezero')
OFFICIAL = BASE / 'IFMTBench'
RUN_OUT = BASE / 'runs' / 'kaggle'
JUDGE_MODEL = 'qwen3.5-397b'   # or 'gemma-4-31b-it' (cheaper/faster); keep the same judge for every model
WORKERS = 12

key = os.environ.get('ADAPTION_API_KEY', '')
if not key:
    try:
        from kaggle_secrets import UserSecretProvider
        key = UserSecretProvider().get_secret('ADAPTION_API_KEY')
    except Exception:
        key = ''
if not key:
    key = getpass('Adaption API key: ')
assert key, 'Adaption API key is required for the official judge'
os.environ['ADAPTION_API_KEY'] = key
os.environ['LLM_API_BASE'] = 'https://api.prod.adaptionlabs.ai/api/v1'
os.environ['LLM_API_KEY'] = key
os.environ['LLM_MODEL_NAME'] = JUDGE_MODEL
os.environ['EVAL_MAX_WORKERS'] = str(WORKERS)
print('judge model:', JUDGE_MODEL, '| workers:', WORKERS)
'''

SCORE_RUN = r'''# Score every generated output with Tencent's unmodified run_eval.py.
gen_root = RUN_OUT / 'generation'
scored_root = RUN_OUT / 'scored'
labels = [l for l in ('base', 'V3.1', 'V4', 'V5') if (gen_root / l).exists()]
print('scoring labels:', labels)
for label in labels:
    gen = gen_root / label
    jobs = []
    pilot_resp = gen / 'pilot.jsonl'
    pilot_inp = RUN_OUT / 'inputs_pilot.jsonl'
    if pilot_resp.exists() and pilot_inp.exists():
        jobs.append(('pilot', [str(pilot_inp)], pilot_resp))
    single = gen / 'single.jsonl'
    if single.exists():
        jobs.append(('single', [str(OFFICIAL / 'data' / 'test_single_constraint.jsonl')], single))
    multi = gen / 'multi.jsonl'
    if multi.exists():
        jobs.append(('multi', [str(OFFICIAL / 'data' / 'test_multi_constraint.jsonl')], multi))
    for split, inputs, resp in jobs:
        out = scored_root / label / split
        cmd = [sys.executable, str(BASE / 'scripts' / 'score_official.py'),
               '--official-repo', str(OFFICIAL), '--input-data', *inputs,
               '--response', str(resp), '--output-dir', str(out),
               '--judge-model', JUDGE_MODEL, '--workers', str(WORKERS)]
        print('\n>>>', label, split)
        subprocess.check_call(cmd)

rows = []
for p in sorted(scored_root.rglob('eval_summary.json')):
    s = json.loads(p.read_text(encoding='utf-8'))
    label, split = p.parts[-4], p.parts[-3]
    rows.append({
        'model': label, 'split': split, 'items': s.get('total_items'),
        'scored': s.get('scored_items'), 'overall_pct': round(100 * s['overall_avg'], 2) if s.get('overall_avg') is not None else None,
        'classes': {k.replace("['", '').replace("']", ''): v.get('avg_score') for k, v in (s.get('single_constraint') or s.get('multi_constraint') or {}).items()},
    })
print('\n=== official IFMTBench results (Adaption judge:', JUDGE_MODEL, ') ===')
for r in rows:
    print(r['model'], r['split'], f"{r['scored']}/{r['items']}", f"{r['overall_pct']}%" if r['overall_pct'] is not None else 'n/a')
(RUN_OUT / 'official_scores.json').write_text(json.dumps({'judge': JUDGE_MODEL, 'rows': rows}, ensure_ascii=False, indent=2), encoding='utf-8')
print('saved', RUN_OUT / 'official_scores.json')
# Refresh downloadable zip with scored outputs included.
with zipfile.ZipFile(BASE / 'localezero-kaggle-results.zip', 'w', zipfile.ZIP_DEFLATED) as z:
    for p in sorted(RUN_OUT.rglob('*')):
        if p.is_file():
            z.write(p, p.relative_to(RUN_OUT.parent))
print('refreshed', BASE / 'localezero-kaggle-results.zip')
'''

md = [nb.v4.new_markdown_cell, nb.v4.new_code_cell]
cells = [
    nb.v4.new_markdown_cell(
        "# LocaleZero-2B · Kaggle benchmark (online cache → offline GPU → online judge)\n\n"
        "**What this notebook needs in `/kaggle/working/localezero` after Part 1**\n\n"
        "| Artifact | Source | Notes |\n|---|---|---|\n"
        "| Base model `Qwen/Qwen3.5-2B` @ `15852e8c…` | Hugging Face snapshot (Part 1) | safetensors snapshot in `cache/models/Qwen3.5-2B` |\n"
        "| LoRA **V3.1** + **V4** | `adapters/IFMTBench-adapters.zip` (from repo `IFMTBench-adapters.zip`) | `V3.1/`, `V4/` inside the zip |\n"
        "| LoRA **V5** | `adapters/LocaleZero-V5.zip` | included in the current bundle; auto-extracted folders work too |\n"
        "| Local held-out tests | `data/test.jsonl` (96), `data/v3-holdout.jsonl` (288), `data/spanish.json` (112) | inside input bundle |\n"
        "| Official IFMTBench evaluator + splits | pinned Hy-MT2 commit `b3e25e3…` (Part 1) | `IFMTBench/run_eval.py`, `data/test_single_constraint.jsonl` (4,506), `data/test_multi_constraint.jsonl` (2,838) |\n"
        "| Python wheels | `cache/wheels` (Part 1) | transformers 5.14.1 + HF stack + judge deps; torch stays the image's CUDA build |\n"
        "| Optional fast-path kernels | `LocaleZero-optional-kernels/` in the same dataset (Part 2) | flash-linear-attention wheels + causal-conv1d sdist; purely optional |\n\n"
        "**How to run**\n"
        "1. Keep the existing dataset attached. The notebook auto-detects the bundle at `/kaggle/input/datasets/machinet5/adation-adapter-benchmarking` (or any `LocaleZero-Kaggle-input.zip`) and the optional kernels at `.../LocaleZero-optional-kernels`. It only **reads** `/kaggle/input` and **writes** `/kaggle/working/localezero`.\n"
        "2. **Part 1 — ONLINE** (Settings → Internet on): caches wheels, the model snapshot, and the official evaluator + data into `/kaggle/working/localezero`.\n"
        "3. **Part 2 — OFFLINE GPU** (internet can be off): installs wheels from disk, loads the local model snapshot, runs `scripts/run_bench_gpu.py`. Results are resumable and saved in `/kaggle/working/localezero/runs/kaggle`.\n"
        "4. **Part 3 — ONLINE scoring** (CPU is fine): runs Tencent's unmodified `run_eval.py` with an Adaption-hosted judge (`qwen3.5-397b` by default; set `JUDGE_MODEL`). Needs a Kaggle Secret `ADAPTION_API_KEY` or one-time prompt.\n\n"
        "**This notebook does not change Kaggle settings:** it sets no accelerator, does not enable/disable internet, does not attach/detach datasets, and never upgrades or replaces torch/CUDA. Import it into the notebook you already have and keep the current GPU and inputs.\n\n"
        "**Note:** the `LocaleZero-Kaggle.ipynb` copy inside the dataset is an older build — import this file instead.\n\n"
        "**Important:** the 84-prompt pilot and the 112-prompt Spanish diagnostic are *not* leaderboard-comparable. Only the full `single` + `multi` official evaluation with the same judge for every model is a proper IFMTBench score."
    ),
    nb.v4.new_markdown_cell("## Part 1 — ONLINE: cache everything into `/kaggle/working`"),
    md[1](SETUP),
    md[1](WHEELS),
    md[1](MODEL),
    md[1](OFFICIAL),
    md[1](MANIFEST),
    nb.v4.new_markdown_cell(
        "## Part 2 — OFFLINE GPU: install from cache and run\n\n"
        "Restart the kernel if you want a clean process, then run these cells in order. Nothing here touches the network: "
        "`HF_HUB_OFFLINE=1`, `TRANSFORMERS_OFFLINE=1`, `pip --no-index --find-links cache/wheels`, and the model is loaded from a local directory.\n\n"
        "**Optional fast-path cell:** `cache/optional-kernels` (copied from the attached dataset) installs `flash-linear-attention` and compiles "
        "`causal-conv1d` for the GPU's actual compute capability. It uses `--no-deps`, never upgrades torch/CUDA, and skips itself cleanly if the folder "
        "is absent or the build fails — the PyTorch fallback then stays active and the benchmark remains valid. It is safe to skip or rerun; the built wheel is cached.\n\n"
        "On a multi-GPU runtime this script uses GPU 0 only (`--device cuda`), which is enough for a 2B model. "
        "Generation is greedy (`do_sample=False`) with the same chat template and token caps as the verified notebooks. "
        "`QUICK_BATCH` / `FULL_BATCH` are defined in the adapter cell; raise them on the 95 GiB Blackwell if you want higher utilization."
    ),
    md[1](OFFLINE_INSTALL),
    md[1](OPTIONAL_KERNELS),
    md[1](ADAPTER_SETUP),
    md[1](RUN_QUICK),
    md[1](RUN_FULL),
    md[1](PACKAGE),
    nb.v4.new_markdown_cell(
        "## Part 3 — ONLINE: official IFMTBench scoring\n\n"
        "Run in a session with internet enabled after Part 2 outputs exist in `/kaggle/working/localezero/runs/kaggle`. "
        "Uses Tencent's unmodified `run_eval.py` via `scripts/score_official.py` and Adaption's OpenAI-compatible endpoint "
        "(`/api/v1/chat/completions`). The API key is read from the `ADAPTION_API_KEY` Kaggle Secret (or prompt) and kept only in memory."
    ),
    md[1](SCORE_SETUP),
    md[1](SCORE_RUN),
]

book = nb.v4.new_notebook()
book.cells = cells
# Deliberately no "kaggle" metadata block: importing this notebook must not reset the
# accelerator, internet flag or attached data sources. Keep the user's Kaggle settings.
book.metadata = {
    "kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"},
    "language_info": {"name": "python"},
}
# Validate
for i, c in enumerate(book.cells):
    if c.cell_type == "code":
        compile(c.source, f"cell-{i}", "exec")
nb.validate(book)
out = ROOT / "notebooks" / "LocaleZero-Kaggle.ipynb"
nb.write(book, out)
print("wrote", out, "cells:", len(book.cells))
