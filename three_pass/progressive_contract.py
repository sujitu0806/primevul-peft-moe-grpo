"""Verified gates for the team's pinned, progressive 1.5B notebook.

Run training against the upstream training implementation bundled in the audited
notebook, not the historical local train.py used to fingerprint completed jobs.
"""

from __future__ import annotations

import argparse
from contextlib import contextmanager
import hashlib
import json
import os
from pathlib import Path
import re
import shutil
import sys
import tempfile

from .artifacts import sha256_file, write_json

BASE = "Qwen/Qwen2.5-Coder-1.5B-Instruct"
MODEL_SHA = "2e1fd397ee46e1388853d2af2c993145b0f1098a"
UPSTREAM = "b7e7c75fc5fd70dfea9e89507cccef1762dbe640"


def read(path):
    return json.loads(path.read_text(encoding="utf-8"))


def adapter_hashes(path):
    names = ("adapter_config.json", "adapter_model.safetensors")
    if path.is_symlink() or any(not (path / n).is_file() or (path / n).is_symlink()
                                 or not (path / n).stat().st_size for n in names):
        raise ValueError(f"Missing or invalid adapter in {path}")
    return {name: sha256_file(path / name) for name in names}


def record_last_step(run, global_step, max_steps):
    config = read(run / "run_config.json")
    if (config.get("pass_id") != "pass1" or config.get("load_best_model_at_end") is not False or
            type(global_step) is not int or global_step < 1 or global_step != max_steps):
        raise ValueError("Pass 1 did not finish under the actual last-step policy.")
    record = {"selection": "last_optimizer_step", "global_step": global_step, "max_steps": max_steps,
              "adapter_sha256": adapter_hashes(run / "candidate_adapter"),
              "run_config_sha256": sha256_file(run / "run_config.json")}
    write_json(run / "last_step_receipt.json", record)
    return record


def stage_weight_source(stage, global_step, max_steps, best_checkpoint):
    if stage not in {"pass2", "pass3"} or type(global_step) is not int or global_step < 1 or global_step != max_steps:
        raise ValueError("Cannot record incomplete progressive training.")
    if best_checkpoint is None:
        return {"selection": "last_step_no_validation_checkpoint_selected", "selected_step": global_step}
    match = re.fullmatch(r"checkpoint-([0-9]+)", Path(best_checkpoint).name)
    if match is None or not 1 <= int(match[1]) <= global_step:
        raise ValueError("Invalid best-validation checkpoint reference.")
    return {"selection": "minimum_scheduled_validation_loss", "selected_step": int(match[1])}


def record_later_stage(run, stage, terminal, summary):
    record = stage_weight_source(stage, **terminal, best_checkpoint=summary["best_checkpoint"])
    record.update(terminal)
    parent = run.parent/("pass1" if stage == "pass2" else "pass2")/"frozen_adapter"
    cfg = read(run/"candidate_adapter"/"adapter_config.json")
    if "source_global_step" in cfg and cfg["source_global_step"] != record["selected_step"]:
        raise ValueError("Saved routed adapter and Trainer disagree on the source step.")
    record.update(stage=stage, adapter_sha256=adapter_hashes(run/"candidate_adapter"),
                  parent_adapter_sha256=adapter_hashes(parent), config_sha256=sha256_file(run/"run_config.json"))
    write_json(run/"stage_weights.json", record)


def freeze_final(run):
    receipt = read(run / "last_step_receipt.json")
    source = run / "candidate_adapter"
    config = read(run / "run_config.json")
    if (receipt.get("selection") != "last_optimizer_step" or
            type(receipt.get("global_step")) is not int or receipt["global_step"] < 1 or
            receipt["global_step"] != receipt.get("max_steps") or
            config.get("pass_id") != "pass1" or config.get("load_best_model_at_end") is not False or
            receipt.get("run_config_sha256") != sha256_file(run / "run_config.json") or
            receipt.get("adapter_sha256") != adapter_hashes(source)):
        raise ValueError("Cannot freeze: final-step provenance or adapter failed verification.")
    dest = run / "frozen_adapter"
    if dest.exists() or (run / "checkpoint_selection.json").exists():
        raise FileExistsError(f"Refusing to overwrite a prior freeze in {run}")
    with tempfile.TemporaryDirectory(dir=run, prefix=".final-") as tmp:
        target = Path(tmp) / "adapter"
        shutil.copytree(source, target)
        if adapter_hashes(target) != receipt["adapter_sha256"]:
            raise ValueError("Adapter changed during freeze.")
        target.rename(dest)
    result = {**receipt, "selection_policy": "last_optimizer_step", "selected_step": receipt["global_step"],
              "selected": {"step": receipt["global_step"], "adapter": str(source.resolve())},
              "frozen_adapter": str(dest.resolve())}
    write_json(run / "checkpoint_selection.json", result)
    return result


def verified_pilot(runs):
    report = read(runs / "pilot_1_5b" / "pilot_metrics.json")
    if (report.get("passed") is not True or report.get("checkpoint_reload_verified") is not True or
            report.get("probe", {}).get("passed") is not True or report.get("pairs") != 32 or
            report.get("pair_metrics", {}).get("counts", {}).get("P-C") != 32 or
            report.get("generation_label_accuracy") != 1.0):
        raise ValueError("Need the successful reloaded 32-pair overfit pilot (not a two-step smoke test).")


def verify_family(path, family, stage):
    cfg = read(path / "adapter_config.json")
    if family == "plain-lora":
        valid = cfg.get("peft_type") == "LORA" and not cfg.get("adapter_type")
    elif family == "routed-lora":
        valid = (cfg.get("adapter_type") == "progressive_top2_of8_lora_moe_v1"
                 and cfg.get("pass_id") == stage and cfg.get("revision") == MODEL_SHA
                 and cfg.get("num_experts") == 8 and cfg.get("top_k") == 2
                 and cfg.get("weights_sha256") == sha256_file(path/"adapter_model.safetensors"))
    else:
        raise ValueError(f"Unknown benchmark adapter family: {family}")
    if not valid:
        raise ValueError(f"{path} is not a verified {family} {stage} adapter.")


def verify_design(prepared, runs):
    """Only progressive runs bind three-pass gates; standalone detection has no CWE/repair shards."""
    family = os.environ.get("PRIMEVUL_PROGRESSIVE_FAMILY")
    if family:
        from .progressive_gate_policy import bind_validation_policy
        policy = os.environ["PRIMEVUL_PROGRESSIVE_GATE_POLICY"]
        # The binding is only created by the preflight, before any optimizer step.
        if not (runs / "gate_policy.json").is_file():
            raise ValueError("Run the validation gate preflight before the pilot or any stage.")
        bind_validation_policy(prepared, runs, policy)
    return family


def attest_pilot(runs, family):
    verified_pilot(runs)
    dest = runs / "pilot_1_5b"
    verify_family(dest/"candidate_adapter", family, "pilot")
    write_json(dest/"pilot_seal.json", {"family": family, "metrics_sha256": sha256_file(dest/"pilot_metrics.json"),
                                       "adapter_sha256": adapter_hashes(dest/"candidate_adapter")})


def verify_family_pilot(runs, family):
    dest = runs/"pilot_1_5b"
    verify_family(dest/"candidate_adapter", family, "pilot")
    if read(dest/"pilot_seal.json") != {"family": family, "metrics_sha256": sha256_file(dest/"pilot_metrics.json"),
                                       "adapter_sha256": adapter_hashes(dest/"candidate_adapter")}:
        raise ValueError("Pilot adapter or report no longer matches its sealed evidence.")


def _review_proof(runs, shard):
    """Bind human approval to the displayed examples, raw source and evidence."""
    rows = [json.loads(line) for line in shard.read_text(encoding="utf-8").splitlines() if line.strip()]
    if (len(rows) != 32 or len({r["idx"] for r in rows}) != 32 or
            any(r.get("cwes") != [r.get("target_text")] or not r.get("target_text") for r in rows)):
        raise ValueError("CWE review must cover 32 distinct examples with a singleton target.")
    evidence_path = runs / "cwe_review_evidence.json"
    evidence_bytes = evidence_path.read_bytes()
    evidence = json.loads(evidence_bytes)
    shard_hash = sha256_file(shard)
    train_hash = read(shard.parent / "manifest.json")["sources"]["train"]["sha256"]
    expected = [(r["idx"], r["metadata"]["project"], r["metadata"]["commit_id"], r["target_text"]) for r in rows]
    actual = [(r["idx"], r["project"], r["commit_id"], r["target_cwe"]) for r in evidence["rows"]]
    if (evidence.get("schema_version") != 1 or evidence.get("review_sha256") != shard_hash
            or not re.fullmatch(r"[a-f0-9]{64}", train_hash) or evidence.get("train_sha256") != train_hash
            or expected != actual):
        raise ValueError("CWE review evidence does not match the original training source and prepared examples.")
    return {"schema_version": 2, "approved": True, "n": 32, "review_sha256": shard_hash,
            "train_sha256": train_hash, "evidence_sha256": hashlib.sha256(evidence_bytes).hexdigest()}


def record_review(runs, shard, typed, *, displayed_evidence_sha256):
    if typed.strip() != "APPROVE 32":
        raise ValueError("Manual CWE review not approved; Pass 2 remains closed.")
    proof = _review_proof(runs, shard)
    if displayed_evidence_sha256 != proof["evidence_sha256"]:
        raise ValueError("Evidence changed after display. Review the new packet before approving.")
    approval = runs / "cwe_review_approval.json"
    if approval.exists():
        if read(approval) != proof:
            raise ValueError("Refusing to replace a previous review approval. Use a fresh run directory.")
        return
    write_json(approval, proof)


def verify_review(runs, prepared):
    proof = read(runs / "cwe_review_approval.json")
    if proof != _review_proof(runs, prepared / "pass2_review_32.jsonl"):
        raise ValueError("Approval does not match the current CWE review evidence.")


def verify_seal(runs, stage):
    directory = runs / stage
    seal = read(directory / ("checkpoint_selection.json" if stage == "pass1" else "gate_seal.json"))
    if seal.get("adapter_sha256") != adapter_hashes(directory / "frozen_adapter"):
        raise ValueError(f"Frozen {stage} does not match its gate evidence.")
    if stage == "pass1":
        if seal.get("selection_policy") != "last_optimizer_step":
            raise ValueError("Expected a verified last-step Pass 1 adapter.")
        receipt = read(directory / "last_step_receipt.json")
        config = read(directory / "run_config.json")
        if (receipt.get("selection") != "last_optimizer_step" or
                config.get("pass_id") != "pass1" or config.get("load_best_model_at_end") is not False or
                receipt.get("run_config_sha256") != sha256_file(directory / "run_config.json") or
                type(seal.get("selected_step")) is not int or seal["selected_step"] < 1 or
                receipt.get("global_step") != seal["selected_step"] or receipt.get("max_steps") != seal["selected_step"] or
                seal["adapter_sha256"] != receipt.get("adapter_sha256")):
            raise ValueError("Invalid last-step receipt for the frozen Pass 1 adapter.")
    else:
        evidence = read(directory / "freeze_evidence.json")
        weights = read(directory / "stage_weights.json")
        parent = runs / ("pass1" if stage == "pass2" else "pass2") / "frozen_adapter"
        if (weights.get("adapter_sha256") != seal["adapter_sha256"] or
                weights.get("parent_adapter_sha256") != adapter_hashes(parent) or
                weights.get("config_sha256") != sha256_file(directory/"run_config.json") or
                seal.get("weights_receipt_sha256") != sha256_file(directory/"stage_weights.json")):
            raise ValueError(f"Frozen {stage} does not match its trained parent chain.")
        if (seal.get("freeze_sha256") != sha256_file(directory / "freeze_evidence.json") or
                evidence.get("pass") != stage or not evidence.get("checks") or
                any(v is not True for v in evidence["checks"].values())):
            raise ValueError(f"Invalid {stage} gate evidence.")


def seal_stage(runs, stage):
    directory = runs / stage
    evidence = read(directory / "freeze_evidence.json")
    frozen = adapter_hashes(directory / "frozen_adapter")
    weights = read(directory / "stage_weights.json")
    if (evidence.get("pass") != stage or not evidence.get("checks") or
            any(v is not True for v in evidence["checks"].values()) or
            frozen != adapter_hashes(directory / "candidate_adapter") or frozen != weights.get("adapter_sha256")):
        raise ValueError(f"Cannot seal {stage}: failed checks or mismatched frozen weights.")
    write_json(directory / "gate_seal.json",
               {"adapter_sha256": frozen, "freeze_sha256": sha256_file(directory / "freeze_evidence.json"),
                "selected_step": weights["selected_step"], "selection": weights["selection"],
                "weights_receipt_sha256": sha256_file(directory/"stage_weights.json")})
    verify_seal(runs, stage)


def require_test_gates(runs, prepared):
    family = verify_design(prepared, runs)
    verified_pilot(runs)
    if family:
        verify_family_pilot(runs, family)
    verify_review(runs, prepared)
    for stage in ("pass1", "pass2", "pass3"):
        verify_seal(runs, stage)
        if family:
            verify_family(runs/stage/"frozen_adapter", family, stage)


def operating_threshold(report):
    point = report["validation_low_fpr_operating_point"]
    if not 0 <= point["realized_fpr"] <= .005:
        raise ValueError("Stored validation operating point exceeds the false-positive cap.")
    # No finite observed cutoff qualified. Never predict YES, even if p == 1.
    return 1.0 + 1e-12 if point["threshold"] is None else point["threshold"]


@contextmanager
def private_scratch(training):
    # The upstream Drive fallback uses a process-global path keyed only by pass
    # name and deletes it at startup. A fresh parent prevents cross-run deletion.
    original = training.checkpoint_directory
    with tempfile.TemporaryDirectory(prefix="primevul-trainer-") as tmp:
        training.checkpoint_directory = lambda out: (Path(tmp) / hashlib.sha256(
            str(Path(out).resolve()).encode()).hexdigest()) if training.on_colab_drive(Path(out)) else original(out)
        try:
            yield
        finally:
            training.checkpoint_directory = original


def train_main(argv):
    from . import train as training
    from transformers import TrainerCallback
    opts = vars(training.build_parser().parse_args(argv))
    for field in ("train_jsonl", "validation_jsonl", "output_dir", "adapter_in"):
        if opts[field] is not None:
            opts[field] = str(opts[field])
    opts["save_total_limit"] = opts["save_total_limit"] or None
    stage = opts["pass_id"]
    if stage not in {"pass1", "pass2", "pass3"}:
        raise ValueError("Use the separate team pilot for pilot training.")
    run = Path(opts["output_dir"])
    family = verify_design(Path(opts["train_jsonl"]).parent, run.parent)
    if family:
        verified_pilot(run.parent)
        verify_family_pilot(run.parent, family)
    if run.exists() and any(run.iterdir()):
        raise FileExistsError(f"Refusing to overwrite the existing training run at {run}.")
    if opts["model_name"] != BASE:
        raise ValueError("The progressive benchmark uses the team's 1.5B model.")
    if stage in {"pass2", "pass3"}:
        prior = "pass1" if stage == "pass2" else "pass2"
        verify_seal(run.parent, prior)
        if family:
            verify_family(run.parent/prior/"frozen_adapter", family, prior)
        verify_review(run.parent, Path(opts["train_jsonl"]).parent)
        if not opts["adapter_in"] or Path(opts["adapter_in"]).resolve() != (run.parent / prior / "frozen_adapter").resolve():
            raise ValueError(f"{stage} must continue the verified frozen {prior} adapter.")
    terminal = {}

    class Completion(TrainerCallback):
        def on_train_end(self, args, state, control, **kwargs):
            terminal.update(global_step=state.global_step, max_steps=state.max_steps)

    config = training.TrainConfig(**opts, load_best_model_at_end=(stage != "pass1"))
    with private_scratch(training):
        result = training.train(config, callbacks=[Completion()])
    if family:
        verify_family(run/"candidate_adapter", family, stage)
    if stage == "pass1":
        record_last_step(run, **terminal)
    else:
        record_later_stage(run, stage, terminal, result)
    return result


def main(argv=None):
    argv = list(sys.argv[1:] if argv is None else argv)
    if argv[:1] == ["pilot"]:
        from . import pilot, train as training
        output = argparse.ArgumentParser(add_help=False)
        output.add_argument("--output-dir", required=True, type=Path)
        output.add_argument("--paired-train-jsonl", required=True, type=Path)
        inputs = output.parse_known_args(argv[1:])[0]
        folder = inputs.output_dir
        family = verify_design(inputs.paired_train_jsonl.parent, folder.parent)
        if folder.exists() and any(folder.iterdir()):
            raise FileExistsError(f"Refusing to overwrite previous pilot in {folder}")
        with private_scratch(training):
            pilot.main(argv[1:])
        if family:
            attest_pilot(folder.parent, family)
        return
    if argv[:1] == ["train"]:
        print(json.dumps(train_main(argv[1:]), indent=2))
        return
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="action", required=True)
    sub.add_parser("freeze-final").add_argument("--run-dir", type=Path, required=True)
    sub.add_parser("verify-final").add_argument("--run-dir", type=Path, required=True)
    args = parser.parse_args(argv)
    if args.action == "verify-final":
        if args.run_dir.name != "pass1":
            raise ValueError("Expected the progressive pass1 run directory.")
        verify_seal(args.run_dir.parent, "pass1")
        return
    print(json.dumps(freeze_final(args.run_dir), indent=2))


if __name__ == "__main__":
    main()
