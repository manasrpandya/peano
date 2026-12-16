#!/usr/bin/env python3
"""Kaggle (T4 x2) continuation of the matched R1/R2 pilot runs.

R1 runs on GPU 0, R2 on GPU 1 (each: searcher + trainer/eval share its GPU, exactly as on the
laptop where gpus=[0,0]). Configuration identical to the pilot from iteration 2 on:
seed 0, 1 searcher x 250 problems/iteration, eval seeds 0-19, everything else released defaults.

Parameters (edit before push):
  TRAIN_HOURS : wall-clock budget for training; trainers are killed afterwards (complete
                checkpoints are kept; a partially finished iteration is discarded on resume).
  FINAL_EVAL  : if set, evaluate the last checkpoint common to both runs on seeds FINAL_EVAL.
  SOURCES     : where run directories are restored from (dataset tarballs or previous output).
"""
import glob, os, re, shutil, signal, subprocess, sys, time, json

TRAIN_HOURS = float(os.environ.get('TRAIN_HOURS', '__TRAIN_HOURS__'))
FINAL_EVAL = '__FINAL_EVAL__'          # e.g. '0 100' or ''
CONDS = '__CONDS__'.split(',')         # e.g. 'pilot_R1,pilot_R2' or 'pilot_R1'
EVAL_HOURS_CAP = 1.6
T0 = time.time()
W = '/kaggle/working'
SRC = '/kaggle/src'
LOG = open(f'{W}/kernel_progress.log', 'a', buffering=1)


def log(*a):
    msg = f'[{time.strftime("%H:%M:%S")} +{(time.time()-T0)/60:.1f}m] ' + ' '.join(map(str, a))
    print(msg, flush=True)
    LOG.write(msg + '\n')


def sh(cmd, **kw):
    log('$', cmd)
    r = subprocess.run(['bash', '-lc', cmd], **kw)
    if r.returncode != 0:
        raise SystemExit(f'command failed ({r.returncode}): {cmd}')


def find_input(name):
    hits = glob.glob(f'/kaggle/input/**/{name}', recursive=True)
    return hits[0] if hits else None


# ---------------------------------------------------------------- setup
os.makedirs(SRC, exist_ok=True)
code = find_input('code.tar.gz')
if code and os.path.isfile(code):
    sh(f'tar -C {SRC} -xzf {code}')
else:  # Kaggle auto-extracts archives into a directory named after them
    code_dir = [d for d in glob.glob('/kaggle/input/**/code', recursive=True) if os.path.isdir(f'{d}/learning')][0]
    sh(f'cp -r {code_dir}/. {SRC}/')
sh('nvidia-smi -L; nproc; free -g')
sh('curl -LsSf https://astral.sh/uv/install.sh | sh')
UV = os.path.expanduser('~/.local/bin/uv')
sh(f'{UV} python install 3.10 && {UV} venv --python 3.10 {SRC}/.venv')
PY = f'{SRC}/.venv/bin/python'
sh(f'grep -v -E "^(torch|triton|nvidia-|cuda-)" {SRC}/reproduction/requirements-lock.txt > /tmp/req.txt; '
   f'{UV} pip install --python {PY} torch==2.14.1 --index-url https://download.pytorch.org/whl/cu126 && '
   f'{UV} pip install --python {PY} -r /tmp/req.txt')
sh('command -v cargo || (curl -sSf https://sh.rustup.rs | sh -s -- -y --profile minimal --default-toolchain 1.99.0)')
sh(f'cd {SRC}/environment && PYO3_PYTHON={PY} ~/.cargo/bin/cargo build --release -q && '
   f'ln -sf ../environment/target/release/libpeano.so {SRC}/learning/peano.so')
sh(f'cd {SRC}/learning && {PY} -c "import peano, torch; print(torch.__version__, torch.cuda.device_count(), (torch.ones(4, device=\'cuda\') * 2).sum().item())"')
NGPU = int(subprocess.run(['bash', '-lc', 'nvidia-smi -L | wc -l'], capture_output=True, text=True).stdout.strip() or 1)
log('setup done')

# ---------------------------------------------------------------- restore runs
os.makedirs(f'{W}/runs', exist_ok=True)
for cond in CONDS:
    dst = f'{W}/runs/{cond}'
    if os.path.isdir(dst):
        continue
    prev = glob.glob(f'/kaggle/input/**/runs/{cond}', recursive=True)
    prev = [p for p in prev if os.path.exists(os.path.join(p, '3.pt'))]
    if prev:  # output of a previous segment
        shutil.copytree(prev[0], dst, ignore=shutil.ignore_patterns('wandb', 'rollouts'))
        log('restored', cond, 'from', prev[0])
    else:
        tb = find_input(f'run_{cond}.tar.gz')
        if tb and os.path.isfile(tb):
            sh(f'tar -C {W}/runs -xzf {tb}')
        else:
            tb = [d for d in glob.glob(f'/kaggle/input/**/run_{cond}/{cond}', recursive=True)][0]
            shutil.copytree(tb, dst)
        log('restored', cond, 'from', tb)
    with open(f'{dst}/commands.log', 'a') as f:
        f.write(f'{time.strftime("%Y-%m-%dT%H:%M:%S%z")} KAGGLE segment start: T4x2, '
                f'GPU {CONDS.index(cond) % NGPU} of {NGPU}, Python 3.10 (uv), torch 2.14.1+cu126\n')


def ckpts(run):
    ks = [int(m.group(1)) for p in os.listdir(run) if (m := re.fullmatch(r'(\d+)\.pt', p))]
    return max(ks) if ks else -1


# ---------------------------------------------------------------- train
procs = {}
for cond, gpu in [(c, i % NGPU) for i, c in enumerate(CONDS)]:
    run = f'{W}/runs/{cond}'
    it = 'false' if cond.endswith('R1') else 'true'
    env = dict(os.environ, CUDA_VISIBLE_DEVICES=str(gpu), WANDB_MODE='offline', WANDB_SILENT='true',
               WANDB_DIR=run, PYTHONHASHSEED='0', OMP_NUM_THREADS='1', MKL_NUM_THREADS='1',
               PYTORCH_CUDA_ALLOC_CONF='expandable_segments:True')
    args = [PY, 'trainer.py', f'hydra.run.dir={run}', '++trainer.seed=0', '++trainer.gpus=[0,0]',
            'trainer.iterations=50', 'trainer.batch_size=250', 'trainer.n_searchers=1',
            'eval_interval=[0,20]', f'trainer.induce_tactics={it}']
    with open(f'{run}/commands.log', 'a') as f:
        f.write(f'{time.strftime("%Y-%m-%dT%H:%M:%S%z")} START {cond} ' + ' '.join(args[2:]) + '\n')
    out = open(f'{run}/stdout.log', 'a')
    procs[cond] = subprocess.Popen(args, cwd=f'{SRC}/learning', env=env, stdout=out, stderr=subprocess.STDOUT,
                                   start_new_session=True)
    log('started', cond, 'pid', procs[cond].pid, 'from ckpt', ckpts(run))

deadline = T0 + TRAIN_HOURS * 3600
while time.time() < deadline and any(p.poll() is None for p in procs.values()):
    time.sleep(120)
    log('ckpts', {c: ckpts(f'{W}/runs/{c}') for c in procs},
        'alive', {c: p.poll() is None for c, p in procs.items()})
for cond, p in procs.items():
    if p.poll() is None:
        os.killpg(p.pid, signal.SIGTERM)
        time.sleep(5)
        try:
            os.killpg(p.pid, signal.SIGKILL)
        except ProcessLookupError:
            pass
    with open(f'{W}/runs/{cond}/commands.log', 'a') as f:
        f.write(f'{time.strftime("%Y-%m-%dT%H:%M:%S%z")} KAGGLE segment end (time budget); '
                f'latest complete checkpoint {ckpts(f"{W}/runs/{cond}")}.pt; exit={p.poll()}\n')
log('training stopped', {c: ckpts(f'{W}/runs/{c}') for c in procs})

# ---------------------------------------------------------------- final eval
if FINAL_EVAL.strip():
    K = min(ckpts(f'{W}/runs/{c}') for c in procs)
    a, b = FINAL_EVAL.split()
    evs = []
    for cond, gpu in [(c, i % NGPU) for i, c in enumerate(CONDS)]:
        env = dict(os.environ, CUDA_VISIBLE_DEVICES=str(gpu), PYTHONHASHSEED='0', OMP_NUM_THREADS='1')
        evs.append(subprocess.Popen([PY, f'{SRC}/reproduction/eval_checkpoint.py', '--run', f'{W}/runs/{cond}',
                                     '--checkpoint', str(K), '--seeds', a, b],
                                    env=env, stdout=open(f'{W}/runs/{cond}/posthoc_eval.log', 'a'),
                                    stderr=subprocess.STDOUT, start_new_session=True))
    log('final eval of checkpoint', K, 'seeds', a, b)
    end = time.time() + EVAL_HOURS_CAP * 3600
    while time.time() < end and any(p.poll() is None for p in evs):
        time.sleep(60)
    for p in evs:
        if p.poll() is None:
            os.killpg(p.pid, signal.SIGKILL)
    log('final eval done', [p.poll() for p in evs])

# drop wandb dirs and searcher rollouts caches from output to keep it small
for d in glob.glob(f'{W}/runs/*/wandb'):
    shutil.rmtree(d, ignore_errors=True)
log('finished')
