"""Modal execution of the Peano R1/R2 pilots (workspace: hesse-research).

Always invoke with the Peano-specific config, never the global ~/.modal.toml:
    export MODAL_CONFIG_PATH=$HOME/.config/modal-peano/config.toml
    ~/.venvs/modal-peano/bin/modal run --detach reproduction/cloud/modal_app.py::launch \
        --conds R1,R2 --target-iterations 5 --max-hours 1.0

Design
* Image: Python 3.10 + the exact package versions verified locally (reproduction/requirements-lock.txt)
  + Rust 1.99.0; the Peano Rust library is COMPILED IN THE IMAGE (not copied from the laptop).
  Source = this repository's working tree (upstream 103c7d1 + patches 01-03).
* State: one Volume per condition (peano-r1 / peano-r2) holding runs/pilot_<cond>; only the
  container for that condition writes it.
* The original trainer runs unchanged as a subprocess. A watcher thread commits the Volume whenever
  a new checkpoint k.pt AND its metrics record exist, samples RAM/VRAM, and (time budget) stops the
  trainer right after a checkpoint once `max_hours` has elapsed, so no partial iteration is lost.
* Preemption / failure: bounded retries; the trainer resumes from the latest checkpoint (patch 01).
  A lock file keyed by the Modal input id prevents two containers working on the same condition.
"""
import json
import os
import pathlib
import shutil
import signal
import subprocess
import threading
import time

import modal

ROOT = pathlib.Path(__file__).resolve().parents[2]
APP_NAME = 'peano-repro'
GPU = 'L4'
CPU = 4.0           # physical cores
MEMORY_MB = 12 * 1024
TIMEOUT_S = 6 * 3600  # hard per-attempt limit
MAX_RETRIES = 2

PINNED = [
    'hydra-core==1.3.8', 'omegaconf==2.3.1', 'numpy==2.2.6', 'wandb==0.31.3',
    'tqdm', 'sympy==1.14.0', 'altair==6.2.2', 'psutil', 'bottle',
]

image = (
    modal.Image.debian_slim(python_version='3.10')
    .apt_install('curl', 'build-essential', 'git')
    .run_commands('curl -sSf https://sh.rustup.rs | sh -s -- -y --profile minimal '
                  '--default-toolchain 1.99.0')
    .pip_install('torch==2.14.1', index_url='https://download.pytorch.org/whl/cu126')
    .pip_install(*PINNED)
    .add_local_dir(str(ROOT / 'environment'), '/opt/peano/environment', copy=True,
                   ignore=['target', 'target/**'])
    .run_commands('cd /opt/peano/environment && PYO3_PYTHON=$(which python) '
                  '/root/.cargo/bin/cargo build --release',
                  'ls -la /opt/peano/environment/target/release/libpeano.so')
    .add_local_dir(str(ROOT / 'learning'), '/opt/peano/learning', copy=True,
                   ignore=['peano.so', '__pycache__', '**/__pycache__', 'outputs', 'outputs/**',
                           'multirun', 'wandb', '*.pkl', '*.pt'])
    .add_local_dir(str(ROOT / 'reproduction'), '/opt/peano/reproduction', copy=True,
                   ignore=['runs', 'runs/**', 'results', 'results/**', 'backups', 'backups/**', '__pycache__', 'cloud/stage', 'cloud/stage/**'])
    .run_commands('ln -sf /opt/peano/environment/target/release/libpeano.so '
                  '/opt/peano/learning/peano.so',
                  'cd /opt/peano/learning && python -c "import peano, torch; print(torch.__version__)"')
)

app = modal.App(APP_NAME, image=image)
VOLS = {'R1': modal.Volume.from_name('peano-r1', create_if_missing=True),
        'R2': modal.Volume.from_name('peano-r2', create_if_missing=True)}


def _latest_complete(run_dir: str):
    'Largest k such that k.pt exists and metrics.jsonl has a record for iteration k.'
    try:
        its = {json.loads(l)['iteration'] for l in open(os.path.join(run_dir, 'metrics.jsonl'))
               if l.strip()}
    except FileNotFoundError:
        its = set()
    ks = [int(p[:-3]) for p in os.listdir(run_dir) if p.endswith('.pt') and p[:-3].isdigit()]
    ks = [k for k in ks if k in its]
    return max(ks) if ks else -1


def _gpu_mem_mb():
    try:
        out = subprocess.run(['nvidia-smi', '--query-gpu=memory.used,utilization.gpu',
                              '--format=csv,noheader,nounits'], capture_output=True, text=True)
        used, util = out.stdout.strip().split(',')
        return float(used), float(util)
    except Exception:
        return None, None


def _tree_rss_mb(pid):
    import psutil
    try:
        p = psutil.Process(pid)
        procs = [p] + p.children(recursive=True)
        return sum(x.memory_info().rss for x in procs if x.is_running()) / 2**20
    except Exception:
        return None


def _run(cond: str, target_iterations: int, max_hours: float):
    vol = VOLS[cond]
    vol.reload()
    run_dir = f'/vol/runs/pilot_{cond}'
    if not os.path.isdir(run_dir):
        raise RuntimeError(f'{run_dir} missing on volume; upload the local state first')

    # Lock against a second container on the same condition (retries share the input id).
    input_id = modal.current_input_id() or 'local'
    lock = os.path.join(run_dir, 'MODAL_LOCK.json')
    if os.path.exists(lock):
        info = json.load(open(lock))
        if info.get('input_id') != input_id and time.time() - info.get('heartbeat', 0) < 900:
            raise RuntimeError(f'another container holds {lock}: {info}')
    def beat():
        json.dump({'input_id': input_id, 'heartbeat': time.time(), 'cond': cond}, open(lock, 'w'))
    beat()

    start_k = _latest_complete(run_dir)
    stamp = time.strftime('%Y%m%dT%H%M%S')
    if os.path.isdir(os.path.join(run_dir, '.hydra')):
        shutil.copytree(os.path.join(run_dir, '.hydra'),
                        os.path.join(run_dir, f'.hydra-launch-before-modal-{stamp}'))
    smi = subprocess.run(['nvidia-smi', '--query-gpu=name,driver_version,memory.total',
                          '--format=csv,noheader'], capture_output=True, text=True).stdout.strip()
    overrides = ['++trainer.seed=0', '++trainer.gpus=[0,0]', f'trainer.iterations={target_iterations}',
                 'trainer.batch_size=250', 'trainer.n_searchers=1', 'eval_interval=[0,20]',
                 f'trainer.induce_tactics={"false" if cond == "R1" else "true"}']
    with open(os.path.join(run_dir, 'commands.log'), 'a') as f:
        f.write(f'{time.strftime("%Y-%m-%dT%H:%M:%S%z")} MODAL START {cond} input={input_id} '
                f'gpu="{smi}" cpu={CPU} mem_mb={MEMORY_MB} resume_from={start_k}.pt '
                f'target_iterations={target_iterations} max_hours={max_hours} {" ".join(overrides)}\n')
    vol.commit()

    env = dict(os.environ, WANDB_MODE='offline', WANDB_DIR=run_dir, WANDB_SILENT='true',
               PYTHONHASHSEED='0', PYTORCH_CUDA_ALLOC_CONF='expandable_segments:True',
               OMP_NUM_THREADS='2', MKL_NUM_THREADS='2')
    log = open(os.path.join(run_dir, 'stdout.log'), 'a')
    proc = subprocess.Popen(['python', 'trainer.py', f'hydra.run.dir={run_dir}'] + overrides,
                            cwd='/opt/peano/learning', env=env, stdout=log, stderr=subprocess.STDOUT,
                            start_new_session=True)

    t0 = time.time()
    last_k = start_k
    res_path = os.path.join(run_dir, 'modal_resources.csv')
    new_file = not os.path.exists(res_path)
    res = open(res_path, 'a')
    if new_file:
        res.write('time,elapsed_s,tree_rss_mb,gpu_mem_mb,gpu_util\n')
    stopped_for_budget = False
    while proc.poll() is None:
        time.sleep(15)
        mem, util = _gpu_mem_mb()
        res.write(f'{time.time():.0f},{time.time() - t0:.0f},{_tree_rss_mb(proc.pid)},{mem},{util}\n')
        res.flush()
        beat()
        k = _latest_complete(run_dir)
        if k > last_k:
            last_k = k
            vol.commit()
            print(f'[{cond}] checkpoint {k}.pt complete; volume committed '
                  f'({(time.time() - t0) / 60:.1f} min since start)', flush=True)
            if time.time() - t0 > max_hours * 3600:
                stopped_for_budget = True
                os.killpg(proc.pid, signal.SIGTERM)
                try:
                    proc.wait(timeout=60)
                except subprocess.TimeoutExpired:
                    os.killpg(proc.pid, signal.SIGKILL)
                break
    rc = proc.wait()
    res.close()
    log.close()
    with open(os.path.join(run_dir, 'commands.log'), 'a') as f:
        f.write(f'{time.strftime("%Y-%m-%dT%H:%M:%S%z")} MODAL END {cond} rc={rc} '
                f'latest={last_k}.pt budget_stop={stopped_for_budget} '
                f'elapsed_h={(time.time() - t0) / 3600:.2f}\n')
    os.remove(lock)
    vol.commit()
    if rc != 0 and not stopped_for_budget:
        raise RuntimeError(f'trainer exited with {rc}; latest complete checkpoint {last_k}.pt')
    return {'cond': cond, 'start': start_k, 'latest': last_k, 'rc': rc,
            'budget_stop': stopped_for_budget, 'hours': (time.time() - t0) / 3600}


common = dict(gpu=GPU, cpu=CPU, memory=MEMORY_MB, timeout=TIMEOUT_S,
              retries=modal.Retries(max_retries=MAX_RETRIES, initial_delay=30.0),
              max_containers=1)


@app.function(volumes={'/vol': VOLS['R1']}, **common)
def train_r1(target_iterations: int, max_hours: float):
    return _run('R1', target_iterations, max_hours)


@app.function(volumes={'/vol': VOLS['R2']}, **common)
def train_r2(target_iterations: int, max_hours: float):
    return _run('R2', target_iterations, max_hours)


@app.function(volumes={'/vol': VOLS['R1']}, gpu=GPU, cpu=CPU, memory=MEMORY_MB, timeout=3 * 3600,
              retries=modal.Retries(max_retries=1, initial_delay=30.0), max_containers=1)
def eval_r1(checkpoint: int, seeds: str = '0,20'):
    return _eval('R1', checkpoint, seeds)


@app.function(volumes={'/vol': VOLS['R2']}, gpu=GPU, cpu=CPU, memory=MEMORY_MB, timeout=3 * 3600,
              retries=modal.Retries(max_retries=1, initial_delay=30.0), max_containers=1)
def eval_r2(checkpoint: int, seeds: str = '0,20'):
    return _eval('R2', checkpoint, seeds)


def _eval(cond, checkpoint, seeds):
    vol = VOLS[cond]
    vol.reload()
    run_dir = f'/vol/runs/pilot_{cond}'
    a, b = seeds.split(',')
    env = dict(os.environ, PYTHONHASHSEED='0')
    subprocess.run(['python', '/opt/peano/reproduction/eval_checkpoint.py', '--run', run_dir,
                    '--checkpoint', str(checkpoint), '--seeds', a, b, '--device', 'cuda'],
                   check=True, env=env, cwd='/opt/peano/learning')
    vol.commit()
    return json.load(open(f'{run_dir}/posthoc-eval/summary-ckpt{checkpoint}-seeds{a}_{b}.json'))


restore_image = modal.Image.debian_slim(python_version='3.10')


def _restore(cond: str, expected_sha: str):
    'Extract /vol/upload/pilot_<cond>.tar.gz into /vol/runs and verify against STATE.json.'
    import hashlib
    import tarfile
    vol = VOLS[cond]
    vol.reload()
    tgz = f'/vol/upload/pilot_{cond}.tar.gz'
    h = hashlib.sha256(open(tgz, 'rb').read()).hexdigest()
    if h != expected_sha:
        raise RuntimeError(f'tarball sha256 mismatch: {h} != {expected_sha}')
    run_dir = f'/vol/runs/pilot_{cond}'
    if os.path.exists(run_dir):
        raise RuntimeError(f'{run_dir} already exists; refusing to overwrite')
    with tarfile.open(tgz) as t:
        for m in t.getmembers():
            if m.name.startswith('/') or '..' in m.name.split('/'):
                raise RuntimeError(f'unsafe member {m.name}')
        t.extractall('/vol')
    state = json.load(open(os.path.join(run_dir, 'STATE.json')))
    bad = [f for f, s in state['sha256'].items()
           if hashlib.sha256(open(os.path.join(run_dir, f), 'rb').read()).hexdigest() != s]
    if bad:
        raise RuntimeError(f'checksum mismatch after extraction: {bad}')
    vol.commit()
    return {'cond': cond, 'verified_files': len(state['sha256']), 'latest': state['latest_checkpoint'],
            'episodes': state['episodes_in_latest'], 'solved': state['successful_episodes']}


@app.function(volumes={'/vol': VOLS['R1']}, image=restore_image, cpu=1.0, memory=1024, timeout=600)
def restore_r1(expected_sha: str):
    return _restore('R1', expected_sha)


@app.function(volumes={'/vol': VOLS['R2']}, image=restore_image, cpu=1.0, memory=1024, timeout=600)
def restore_r2(expected_sha: str):
    return _restore('R2', expected_sha)


@app.local_entrypoint()
def restore(cond: str, sha: str):
    print({'R1': restore_r1, 'R2': restore_r2}[cond].remote(sha))


@app.local_entrypoint()
def launch(conds: str = 'R1,R2', target_iterations: int = 5, max_hours: float = 1.0):
    fns = {'R1': train_r1, 'R2': train_r2}
    calls = [fns[c].spawn(target_iterations, max_hours) for c in conds.split(',')]
    for c in calls:
        print('spawned', c.object_id)
