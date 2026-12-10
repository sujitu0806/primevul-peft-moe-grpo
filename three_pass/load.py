"""Load a trained adapter from three_pass/weights and use it. Needs a CUDA GPU (bf16) and the pinned packages.

    from three_pass.load import load_trained, detect, classify_cwe, repair
    model, tok = load_trained("routed", "pass3")      # or "plain"; stage "pass1" | "pass2" | "pass3"; or "base"
    detect(model, tok, [code])                        # -> [P(vulnerable)], P(YES) normalized over YES/NO
    classify_cwe(model, tok, [code])                  # -> ["CWE-787" or None]
    repair(model, tok, [code], cwes=["CWE-787"])      # -> [fixed function text]
"""
from pathlib import Path

from . import moe_pipeline as mp

WEIGHTS = Path(__file__).resolve().parent / "weights"


def adapter_path(family: str, stage: str = "pass3", weights: Path = WEIGHTS) -> Path:
    return Path(weights) / family / stage / "frozen_adapter"


def load_trained(family: str, stage: str = "pass3", *, weights: Path = WEIGHTS):
    """family: 'plain' (rank-16 LoRA), 'routed' (LoRA-MoE, top-2 of 8) or 'base' (untuned Qwen). Eval mode."""
    if family == "base":
        model, tok = mp.load("base")
    else:
        path = adapter_path(family, stage, weights)
        if not (path / "adapter_model.safetensors").is_file():
            raise FileNotFoundError(f"No adapter weights in {path}. Supply weights=Path(...) pointing "
                                    "to your trained adapter tree; main contains configurations only.")
        model, tok = mp.load(family, path)
    model.eval()
    return model, tok


def detect(model, tok, funcs) -> list[float]:
    return mp._detect_scores(model, tok, [{"idx": i, "label": 1, "func": f} for i, f in enumerate(funcs)])


def classify_cwe(model, tok, funcs) -> list[str | None]:
    from .contracts import CWE_TASK, parse_cwe
    return [parse_cwe(a) for a, _ in mp.generate(model, tok, CWE_TASK, funcs, [None] * len(funcs), max_new_tokens=8)]


def repair(model, tok, funcs, cwes=None, *, max_new_tokens: int = mp.MAX_LEN) -> list[str]:
    from .contracts import REPAIR_TASK
    cwes = cwes or [None] * len(funcs)
    return [a for a, _ in mp.generate(model, tok, REPAIR_TASK, funcs, cwes, max_new_tokens=max_new_tokens, batch=32)]
