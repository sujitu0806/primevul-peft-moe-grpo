"""Run the attacker-defender pipeline on Modal (Python 3.11, modal==1.7.0). From the repository root:

    python -m adversary.modal_run --prepared PATH/TO/prepared --confirm calibrate
    python -m adversary.modal_run --prepared PATH/TO/prepared --confirm tests
    python -m adversary.modal_run --prepared PATH/TO/prepared --confirm train --run full [--control]
    python -m adversary.modal_run --prepared PATH/TO/prepared --confirm eval --run full

Results are copied to --out-dir/<run>/. Finished training runs and evaluations are cached on the volume.
"""
import argparse
import json
from pathlib import Path
import sys

REPO = Path(__file__).resolve().parents[1]
CODE, OUT = "/opt/fix", "/pipe"
VOLUME = "primevul-adversary"
PACKAGES = ("transformers==4.51.3", "accelerate==1.6.0", "tokenizers==0.21.1", "huggingface-hub==0.30.2",
            "safetensors==0.5.3", "peft==0.15.2", "jinja2==3.1.6", "numpy<2.3")
SAST = ("flawfinder==2.0.19", "tree-sitter-language-pack==1.29.0")


def _remote(spec):
    import sys
    sys.path.insert(0, "/opt/fix")
    import json
    import os
    from pathlib import Path
    import subprocess
    import modal
    vol = modal.Volume.from_name(spec["volume"])
    vol.reload()
    prepared = Path("/pipe/prepared")
    if spec["kind"] == "tests":
        r = subprocess.run([sys.executable, "-m", "pytest", "-q", "-p", "no:cacheprovider", "adversary"],
                           cwd="/opt/fix", capture_output=True, text=True, env={**os.environ, "PYTHONPATH": "/opt/fix"})
        return {"returncode": r.returncode, "tail": (r.stdout + r.stderr)[-4000:],
                "cppcheck": subprocess.run(["cppcheck", "--version"], capture_output=True, text=True).stdout.strip()}
    if spec["kind"] == "calibrate":
        from adversary.calibrate import calibrate
        out = Path("/pipe/calibration.json")
        result = calibrate(prepared, workers=os.cpu_count())
        result["cppcheck"] = subprocess.run(["cppcheck", "--version"], capture_output=True, text=True).stdout.strip()
        out.write_text(json.dumps(result))
        vol.commit()
        return result
    if spec["kind"] == "probe":
        from adversary.train_loop import probe
        return probe(prepared, Path("/pipe") / spec["run"])
    if spec["kind"] == "train":
        from adversary.train_loop import run_remote
        return run_remote(spec, prepared, Path("/pipe") / spec["run"], vol.commit)
    if spec["kind"] == "eval":
        from adversary.evaluate import run_remote
        return run_remote(spec, prepared, Path("/pipe"), vol.commit)
    raise ValueError(spec["kind"])


def application(modal, volume=VOLUME, gpu_type="B200"):
    from three_pass import pair_grpo_run as grpo
    image = (modal.Image.debian_slim(python_version="3.11").apt_install("cppcheck")
             .pip_install("torch==2.8.0", index_url="https://download.pytorch.org/whl/cu128")
             .pip_install(*PACKAGES, *SAST, "pytest")
             .env({"HF_HOME": "/opt/hf", "USE_TF": "0", "USE_FLAX": "0", "TOKENIZERS_PARALLELISM": "false", "PYTHONPATH": CODE})
             .run_commands('python -c "from huggingface_hub import snapshot_download; '
                           f"snapshot_download('{grpo.MODEL}', revision='{grpo.REVISION}', "
                           "allow_patterns=['*.safetensors','*.json','*.txt','*.jinja','*.model'])\""))
    for pkg in ("three_pass", "adversary"):
        for f in sorted((REPO / pkg).glob("*.py")):
            image = image.add_local_file(f, f"{CODE}/{pkg}/{f.name}")
    for f in sorted((REPO / "three_pass" / "weights" / "routed").glob("pass*/frozen_adapter/*")):
        image = image.add_local_file(f, f"{CODE}/three_pass/weights/routed/{f.relative_to(REPO / 'three_pass/weights/routed')}")
    vol = modal.Volume.from_name(volume, create_if_missing=True)
    app = modal.App(volume)
    common = dict(image=image, retries=0, volumes={OUT: vol}, startup_timeout=600, scaledown_window=2,
                  single_use_containers=True, serialized=True, include_source=False,
                  env={"TRANSFORMERS_OFFLINE": "1", "HF_HUB_OFFLINE": "1"})
    gpu = app.function(gpu=gpu_type, cpu=(16, 16), memory=(65536, 65536), max_containers=6, timeout=8 * 3600,
                       name="gpu", **common)(_remote)
    cpu = app.function(cpu=(32, 32), memory=(32768, 32768), timeout=3600, name="cpu", **common)(_remote)
    return app, gpu, cpu, vol


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("kind", choices=["calibrate", "tests", "train", "eval", "probe"])
    p.add_argument("--confirm", action="store_true")
    p.add_argument("--run", default="full")
    p.add_argument("--control", action="store_true", help="train: defender-only control (no attacker fakes)")
    p.add_argument("--pilot", action="store_true")
    p.add_argument("--gpu", default="B200")
    p.add_argument("--prepared", type=Path, required=True)
    p.add_argument("--volume", default=VOLUME)
    p.add_argument("--out-dir", type=Path, default=REPO / "adversary_runs")
    p.add_argument("--set", nargs="*", default=[], help="train overrides key=value (ints/floats)")
    a = p.parse_args()
    if not a.confirm:
        p.error("Nothing submitted; use --confirm.")
    import modal
    assert sys.version_info[:2] == (3, 11) and modal.__version__ == "1.7.0", "Use Python 3.11 and modal 1.7.0."
    app, gpu, cpu, vol = application(modal, a.volume, a.gpu)
    try:
        listed = {e.path for e in vol.listdir("/prepared")}
    except Exception:
        listed = set()
    if not listed:
        with vol.batch_upload() as b:
            b.put_directory(str(a.prepared), "/prepared")
        print("uploaded prepared data", flush=True)
    dest = a.out_dir / a.run
    dest.mkdir(parents=True, exist_ok=True)
    overrides = {k: json.loads(v) for k, v in (s.split("=", 1) for s in a.set)}
    with modal.enable_output(), app.run(detach=True):
        base = {"volume": a.volume, "run": a.run}
        if a.kind in ("calibrate", "tests"):
            r = cpu.remote({**base, "kind": a.kind})
            (a.out_dir / f"{a.kind}.json").write_text(json.dumps(r, indent=1) + "\n")
            print(json.dumps(r, indent=1)[:6000])
        elif a.kind == "probe":
            r = gpu.remote({**base, "kind": "probe"})
            (dest / "probe.json").write_text(json.dumps(r, indent=1) + "\n")
            print(json.dumps({k: {kk: vv for kk, vv in v.items() if kk != "examples"} for k, v in r.items()}, indent=1))
        elif a.kind == "train":
            arm = "control" if a.control else "adversarial"
            r = gpu.remote({**base, "kind": "train", "arm": arm, "pilot": a.pilot, "overrides": overrides})
            (dest / f"train-{arm}.json").write_text(json.dumps(r, indent=1) + "\n")
            print(json.dumps({k: v for k, v in r.items() if k != "history"}, indent=1))
        else:
            from adversary.evaluate import ATTACKERS, PARTS
            for m, r in zip(ATTACKERS, [gpu.spawn({**base, "kind": "eval", "model": m, "part": "make_attacks", "pilot": a.pilot})
                                        for m in ATTACKERS]):
                print("attacks", m, r.get(), flush=True)
            calls = {(m, part): gpu.spawn({**base, "kind": "eval", "model": m, "part": part, "pilot": a.pilot})
                     for m in ("routed-pass1", "control", "adversarial") for part in PARTS}
            for (m, part), call in calls.items():
                try:
                    (dest / f"eval-{m}-{part}.json").write_text(json.dumps(call.get()) + "\n")
                    print("evaluated", m, part, flush=True)
                except Exception as e:
                    print(f"{m} {part}: EVAL FAILED {type(e).__name__}: {str(e)[:400]}", flush=True)

if __name__ == "__main__":
    main()
