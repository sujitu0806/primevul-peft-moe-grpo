"""Train plain LoRA and routed LoRA-MoE through Passes 1-3 (ungated) on Modal B200s, then evaluate each pass's
adapter and the untuned pretrained Qwen on the same prompts. This is the launcher that produced three_pass/results.

Requires Python 3.11 and modal==1.7.0 (pip install modal==1.7.0; modal setup). From the repository root:
    python -m three_pass.modal_run --prepared PATH/TO/prepared --confirm --pilot   # ~5 min smoke test
    python -m three_pass.modal_run --prepared PATH/TO/prepared --confirm --run full
--pilot: MoE unit tests, 3 longest-batch steps per pass, tiny evaluations. Finished stages and evaluations are
cached on the Modal volume, so rerunning the same --run resumes instead of repeating work.
"""
import argparse
import json
from pathlib import Path
import sys
import threading
import time

REPO = Path(__file__).resolve().parents[1]
CODE, OUT = "/opt/fix", "/pipe"
VOLUME = "primevul-three-pass"
TESTS = ["three_pass/test_moe.py", "three_pass/test_moe_fast.py"]
PACKAGES = ("transformers==4.51.3", "accelerate==1.6.0", "tokenizers==0.21.1", "huggingface-hub==0.30.2",
            "safetensors==0.5.3", "peft==0.15.2", "jinja2==3.1.6")


def _remote(spec):
    import sys
    sys.path.insert(0, "/opt/fix")
    import json
    import os
    from pathlib import Path
    import subprocess
    import modal
    vol = modal.Volume.from_name(spec["volume"])
    if spec["kind"] == "tests":
        r = subprocess.run([sys.executable, "-m", "pytest", "-q", "-p", "no:cacheprovider", *spec["files"]],
                           cwd="/opt/fix", capture_output=True, text=True, env={**os.environ, "PYTHONPATH": "/opt/fix"})
        return {"returncode": r.returncode, "tail": (r.stdout + r.stderr)[-4000:]}
    from three_pass import moe_pipeline as mp
    vol.reload()
    prepared, root = Path("/pipe/prepared"), Path("/pipe") / spec["run"]
    if spec["kind"] == "train":
        return mp.train_pass(spec["family"], spec["stage"], prepared, root, steps=spec.get("steps"), commit=vol.commit)
    out = root / "eval" / f"{spec['model'].replace('/', '-')}-{spec['part']}.json"
    if out.is_file():
        return json.loads(out.read_text())
    if spec["model"] == "base":
        model, tok = mp.load("base")
    else:
        family, stage = spec["model"].split("/")
        model, tok = mp.load(family, root / family / stage / "frozen_adapter")
    model.eval()
    part, limit = spec["part"], spec.get("limit")
    if part.startswith("detect"):
        _, split, lo, hi = part.split(":")
        result = mp.detection(model, tok, prepared, split, int(lo), int(hi))
    elif part == "cwe":
        result = mp.cwe_task(model, tok, prepared, limit)
    elif part == "repair":
        result = mp.repair_task(model, tok, prepared, limit=limit)
    elif part == "routing":
        result = mp.routing_usage(model, tok, prepared, limit or 256)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(result))
    vol.commit()
    return result


def application(modal, volume=VOLUME):
    from three_pass import pair_grpo_run as grpo
    image = (modal.Image.debian_slim(python_version="3.11")
             .pip_install("torch==2.8.0", index_url="https://download.pytorch.org/whl/cu128").pip_install(*PACKAGES, "pytest")
             .env({"HF_HOME": "/opt/hf", "USE_TF": "0", "USE_FLAX": "0", "TOKENIZERS_PARALLELISM": "false", "PYTHONPATH": CODE})
             .run_commands('python -c "from huggingface_hub import snapshot_download; '
                           f"snapshot_download('{grpo.MODEL}', revision='{grpo.REVISION}', "
                           "allow_patterns=['*.safetensors','*.json','*.txt','*.jinja','*.model'])\""))
    for f in sorted((REPO / "three_pass").glob("*.py")):
        image = image.add_local_file(f, f"{CODE}/three_pass/{f.name}")
    vol = modal.Volume.from_name(volume, create_if_missing=True)
    app = modal.App(volume)
    common = dict(image=image, retries=0, volumes={OUT: vol}, startup_timeout=300, scaledown_window=2,
                  single_use_containers=True, serialized=True, include_source=False,
                  env={"TRANSFORMERS_OFFLINE": "1", "HF_HUB_OFFLINE": "1"})
    gpu = app.function(gpu="B200", cpu=(8, 8), memory=(65536, 65536), max_containers=10, timeout=4 * 3600, name="gpu", **common)(_remote)
    cpu = app.function(cpu=(4, 4), memory=(16384, 16384), timeout=1800, name="cpu", **common)(_remote)
    return app, gpu, cpu, vol


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--confirm", action="store_true")
    p.add_argument("--pilot", action="store_true")
    p.add_argument("--run", default="full")
    p.add_argument("--families", nargs="+", default=["plain", "routed"])
    p.add_argument("--prepared", type=Path, required=True, help="output of: python -m three_pass.data RAW_DIR OUT_DIR")
    p.add_argument("--volume", default=VOLUME, help="Modal volume for adapters and cached evaluations")
    p.add_argument("--out-dir", type=Path, default=REPO / "three_pass_runs", help="local copy of results")
    a = p.parse_args()
    if not a.confirm:
        p.error("Nothing submitted; use --confirm.")
    import modal
    assert sys.version_info[:2] == (3, 11) and modal.__version__ == "1.7.0", "Use Python 3.11 and modal 1.7.0."
    run = f"pilot-{int(time.time())}" if a.pilot else a.run
    PREPARED = a.prepared
    dest = a.out_dir / run
    dest.mkdir(parents=True, exist_ok=True)
    app, gpu, cpu, vol = application(modal, a.volume)
    try:
        listed = {e.path for e in vol.listdir("/prepared")}
    except Exception:
        listed = set()
    if not listed:
        with vol.batch_upload() as b:
            b.put_directory(str(PREPARED), "/prepared")
        print("uploaded prepared data", flush=True)
    steps = 3 if a.pilot else None
    limit = 8 if a.pilot else None
    detect_full = ([f"detect:validation_paired:0:{64 if a.pilot else 1124}", f"detect:test_paired:0:{64 if a.pilot else 1128}"] +
                   ([] if a.pilot else [f"detect:test:{i * 25911 // 4}:{(i + 1) * 25911 // 4}" for i in range(4)]))
    lock = threading.Lock()

    def save(name, value):
        with lock:
            (dest / name).write_text(json.dumps(value) + "\n")

    def evaluate(model, parts):
        calls = {part: gpu.spawn({"kind": "eval", "volume": a.volume, "run": run, "model": model, "part": part, "limit": limit}) for part in parts}
        for part, call in calls.items():
            try:
                save(f"{model.replace('/', '-')}-{part.replace(':', '_')}.json", call.get())
                print("evaluated", model, part, flush=True)
            except Exception as e:
                print(f"{model} {part}: EVAL FAILED {type(e).__name__}: {str(e)[:300]}", flush=True)

    def family(fam):
        threads = []
        for stage in ("pass1", "pass2", "pass3"):
            try:
                info = gpu.remote({"kind": "train", "volume": a.volume, "run": run, "family": fam, "stage": stage, "steps": steps})
            except Exception as e:
                print(f"{fam} {stage}: TRAIN FAILED {type(e).__name__}: {str(e)[:300]}", flush=True)
                return
            save(f"train-{fam}-{stage}.json", info)
            print(f"{fam} {stage}: trained {info['steps_run']} steps in {info['seconds'] / 60:.1f} min, "
                  f"gradients {info['first_step_gradients']}", flush=True)
            parts = detect_full[:2] if stage != "pass3" else detect_full + ["cwe", "repair"] + (["routing"] if fam == "routed" else [])
            if stage == "pass2":
                parts = parts + ["cwe"]
            if stage == "pass1" and fam == "routed":
                parts = parts + ["routing"]
            t = threading.Thread(target=evaluate, args=(f"{fam}/{stage}", parts))
            t.start()
            threads.append(t)
        for t in threads:
            t.join()

    with modal.enable_output(), app.run(detach=True):
        tests = cpu.spawn({"kind": "tests", "volume": a.volume, "files": TESTS})
        workers = [threading.Thread(target=evaluate, args=("base", detect_full + ["cwe", "repair"]))]
        workers += [threading.Thread(target=family, args=(f,)) for f in a.families]
        for t in workers:
            t.start()
        r = tests.get()
        save("moe-tests.json", r)
        print(f"MoE tests returncode {r['returncode']}:\n{r['tail'][-1500:]}", flush=True)
        for t in workers:
            t.join()


if __name__ == "__main__":
    main()
