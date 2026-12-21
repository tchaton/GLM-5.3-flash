#!/usr/bin/env python3
"""Allow Fireworks-parity MoE LoRA (attention + KDA + dense MLP + shared_experts)
in SGLang without wrapping routed `FusedMoE` experts or allocating 96+ GiB of unused
4D per-expert LoRA buffers, preserving full Hopper SM90 `deep_gemm` / `MEGA_MOE`
kernels when `SGLANG_LORA_SKIP_ROUTED_MOE=1`.

Usage:
    python3 apply_sglang_lora_skip_routed_moe.py          # apply
    python3 apply_sglang_lora_skip_routed_moe.py --revert # restore backups
"""

from __future__ import annotations

import argparse
import pathlib
import shutil

BACKUP_SUFFIX = ".orig_skip_routed_moe"


def target_paths() -> tuple[pathlib.Path, pathlib.Path]:
    import sglang.srt.lora.lora_manager as lm
    import sglang.srt.lora.mem_pool as mp

    return pathlib.Path(lm.__file__).resolve(), pathlib.Path(mp.__file__).resolve()


def patch_one(path: pathlib.Path, old: str, new: str) -> None:
    backup = path.with_suffix(path.suffix + BACKUP_SUFFIX)
    if not backup.exists():
        shutil.copy2(path, backup)
        print(f"Backed up {path} -> {backup}")
    src = backup.read_text()
    assert old in src, f"Expected snippet not found in {path}:\n{old}"
    path.write_text(src.replace(old, new, 1))
    print(f"Patched {path}")


def revert_one(path: pathlib.Path) -> None:
    backup = path.with_suffix(path.suffix + BACKUP_SUFFIX)
    if backup.exists():
        shutil.copy2(backup, path)
        print(f"Restored {path} from {backup}")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--revert", action="store_true")
    args = ap.parse_args()
    lm_path, mp_path = target_paths()

    if args.revert:
        revert_one(lm_path)
        revert_one(mp_path)
        return

    patch_one(
        lm_path,
        '            if isinstance(module, (FusedMoE, InklingBatchDenseMLP)) and all(\n'
        '                x in self.target_modules for x in ["gate_up_proj", "down_proj"]\n'
        "            ):",
        '            if (\n'
        '                not (__import__("os").environ.get("SGLANG_LORA_SKIP_ROUTED_MOE") == "1" and isinstance(module, FusedMoE))\n'
        '                and isinstance(module, (FusedMoE, InklingBatchDenseMLP))\n'
        '                and all(x in self.target_modules for x in ["gate_up_proj", "down_proj"])\n'
        "            ):",
    )

    patch_one(
        mp_path,
        "                    # MoE expert version (4D)\n"
        '                    moe_key = f"{module_name}_moe"\n'
        "                    buffer[moe_key] = alloc_per_layer(moe_key, get_lora_shape_fn)",
        '                    # MoE expert version (4D) — skip when Fireworks-parity mode leaves routed FusedMoE untouched\n'
        '                    if __import__("os").environ.get("SGLANG_LORA_SKIP_ROUTED_MOE") != "1":\n'
        '                        moe_key = f"{module_name}_moe"\n'
        "                        buffer[moe_key] = alloc_per_layer(moe_key, get_lora_shape_fn)",
    )


if __name__ == "__main__":
    main()
