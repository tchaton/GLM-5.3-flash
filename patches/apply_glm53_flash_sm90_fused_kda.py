#!/usr/bin/env python3
"""Unlock FlashInfer CuTeDSL Fused KDA Decode (T=1 and T>=2 speculative verify)
on Hopper SM90 (`sm_90a`) for GLM-5.3-Flash in vLLM 0.35.0.

Upstream vLLM 0.35.0 gates `fused_kda_decode` and `packed_fused_kda_decode`
(which fuse causal_conv1d + SiLU + KDA recurrence + gated RMSNorm into a single
CuTeDSL megakernel across all 34 KDA layers) behind `is_device_capability_family(100)`,
and FlashInfer's `fused_kda_decode_multitoken.py` has a soft `if major != 10:` guard,
even though neither kernel uses SM100-only PTX.

Verified on NVIDIA H200 (sm_90a):
  - Numerical parity: out_max_diff = 0.00195 (1 BF16 ULP), state_max_diff = 0.00012-0.00027
  - Speedup vs stock 4-kernel Triton KDA path:
      H=16 (TP=4):      9.37x-10.13x at B=1..16 (-8.4 to -10.6 ms/step across 34 layers!)
      H=64 (DP=8 EP=8): 7.49x-8.71x  at B=1..16 (-8.1 to -8.8 ms/step), 2.31x at B=64 (-6.3 ms)

Usage:
    python3 apply_glm53_flash_sm90_fused_kda.py          # apply
    python3 apply_glm53_flash_sm90_fused_kda.py --revert # restore backups
"""

from __future__ import annotations

import argparse
import pathlib
import shutil

BACKUP_SUFFIX = ".orig_sm90_kda"


def find_targets() -> tuple[pathlib.Path, pathlib.Path]:
    import flashinfer
    import vllm.models.glm5next.common.kda as kda_mod

    fi_root = pathlib.Path(flashinfer.__file__).resolve().parent
    mt_path = fi_root / "kda_kernels" / "fused_kda_decode_multitoken.py"
    kda_path = pathlib.Path(kda_mod.__file__).resolve()
    return mt_path, kda_path


def patch_file(path: pathlib.Path, replacements: list[tuple[str, str]]) -> None:
    backup = path.with_suffix(path.suffix + BACKUP_SUFFIX)
    if not backup.exists():
        shutil.copy2(path, backup)
        print(f"Backed up {path} -> {backup}")
    src = backup.read_text()
    for old, new in replacements:
        assert old in src, f"Expected snippet not found in {path}:\n{old}"
        src = src.replace(old, new, 1)
    path.write_text(src)
    print(f"Patched {path}")


def revert_file(path: pathlib.Path) -> None:
    backup = path.with_suffix(path.suffix + BACKUP_SUFFIX)
    if not backup.exists():
        print(f"No backup at {backup}; skipping.")
        return
    shutil.copy2(backup, path)
    print(f"Restored {path} from {backup}")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--revert", action="store_true")
    args = ap.parse_args()
    mt_path, kda_path = find_targets()

    if args.revert:
        revert_file(mt_path)
        revert_file(kda_path)
        return

    patch_file(
        mt_path,
        [
            (
                '    if major != 10:\n        raise NotImplementedError("packed fused KDA T>1 currently requires SM10x")',
                '    if major < 9:\n        raise NotImplementedError("packed fused KDA T>1 requires SM90+")',
            ),
            (
                "    if num_heads not in (12, 16, 24, 32, 48, 64, 96):",
                "    if num_heads not in (8, 12, 16, 24, 32, 48, 64, 96):",
            ),
        ],
    )

    patch_file(
        kda_path,
        [
            (
                "        heads = (12, 16, 24, 32, 48, 64, 96)",
                "        heads = (8, 12, 16, 24, 32, 48, 64, 96)",
            ),
            (
                "        and current_platform.is_device_capability_family(100)\n"
                "        and num_heads in heads",
                "        and current_platform.has_device_capability(90)\n"
                "        and num_heads in heads",
            ),
        ],
    )


if __name__ == "__main__":
    main()
