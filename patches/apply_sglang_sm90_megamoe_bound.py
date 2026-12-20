#!/usr/bin/env python3
"""Pass exact `num_tokens_bound` to `deep_gemm.fp8_mega_moe` on Hopper SM90 in SGLang.

Upstream SGLang `run_sm90_mega_routed()` omits `num_tokens_bound`, causing
`sgl-deep-gemm` to always pick the SM90 persistent schedule for the full symmetric
buffer capacity (`SGLANG_OPT_DEEPGEMM_MEGA_MOE_NUM_MAX_TOKENS_PER_RANK`, e.g. 4096)
even for small/medium decode batches (`M=2..256`).

During DP-Attention CUDA graph capture, every rank captures the same padded
`num_tokens`, so `num_tokens_bound = max(num_tokens, 1)`. In eager mode,
`max(get_dp_global_num_tokens())` provides the exact global per-rank upper bound.

Usage:
    python3 apply_sglang_sm90_megamoe_bound.py          # apply
    python3 apply_sglang_sm90_megamoe_bound.py --revert # restore backup
"""

from __future__ import annotations

import argparse
import pathlib
import shutil

BACKUP_SUFFIX = ".orig_sm90_bound"


def find_target() -> pathlib.Path:
    import sglang.srt.layers.moe.mega_moe_sm90 as mod

    return pathlib.Path(mod.__file__).resolve()


def apply_patch(path: pathlib.Path) -> None:
    backup = path.with_suffix(path.suffix + BACKUP_SUFFIX)
    if not backup.exists():
        shutil.copy2(path, backup)
        print(f"Backed up {path} -> {backup}")

    src = backup.read_text()

    old_call = """    deep_gemm.fp8_mega_moe(
        y,
        experts.mega_l1_weights,
        experts.mega_l2_weights,
        buf,
        recipe=(128, 128, 128),
        activation="swiglu",
        activation_clamp=activation_clamp,
        fast_math=True,
    )"""

    new_call = """    from sglang.srt.layers.dp_attention import get_dp_global_num_tokens
    from sglang.srt.model_executor.cuda_graph_runner import get_is_capture_mode

    num_tokens_bound = None
    if get_is_capture_mode():
        num_tokens_bound = min(max(int(num_tokens), 1), int(buf.num_max_tokens_per_rank))
    else:
        counts = get_dp_global_num_tokens()
        if counts:
            num_tokens_bound = min(
                max(max(int(c) for c in counts), int(num_tokens), 1),
                int(buf.num_max_tokens_per_rank),
            )

    deep_gemm.fp8_mega_moe(
        y,
        experts.mega_l1_weights,
        experts.mega_l2_weights,
        buf,
        recipe=(128, 128, 128),
        activation="swiglu",
        activation_clamp=activation_clamp,
        fast_math=True,
        num_tokens_bound=num_tokens_bound,
    )"""

    assert old_call in src, "Expected fp8_mega_moe call block not found"
    src = src.replace(old_call, new_call, 1)
    path.write_text(src)
    print(f"Patched {path} to pass per-batch num_tokens_bound to fp8_mega_moe.")


def revert_patch(path: pathlib.Path) -> None:
    backup = path.with_suffix(path.suffix + BACKUP_SUFFIX)
    if not backup.exists():
        print(f"No backup found at {backup}; nothing to revert.")
        return
    shutil.copy2(backup, path)
    print(f"Restored {path} from {backup}.")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--revert", action="store_true")
    args = ap.parse_args()
    target = find_target()
    if args.revert:
        revert_patch(target)
    else:
        apply_patch(target)


if __name__ == "__main__":
    main()
