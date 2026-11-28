# SPDX-License-Identifier: Apache-2.0
"""Opt-in SGLang source patches for GLM-5.3 / DeepSeek-V4 on Ascend NPU.

These are compatibility shims discovered while bringing up GLM-5.3-Flash,
DeepSeek-V4-Flash and DeepSeek-V4.1 on ``sglang:v0.5.23-cann9.1.0``. They are
**not applied automatically**; run this module (or call :func:`apply_all`) to
patch the installed SGLang sources in place. Every edit is idempotent, backs up
the original file, and is syntax-checked before writing.

The full narrative, per-model progress and the residual blockers (missing CANN
ops such as ``aclnnSparseAttnSharedkvMetadata`` / ``aclnnHcPre`` and the
triton-ascend FLA/KDA incompatibility) are documented in
``docs/mp_mode/sglang_npu_adaptation_log.md`` section 8.
"""

# Standard
from __future__ import annotations

import ast
import importlib.util
import os
import pathlib
import shutil
import sys
import tempfile
import time
from typing import Callable

_BACKUP_ENV = "LMCACHE_ASCEND_SGLANG_BACKUP_DIR"


def _backup_dir() -> pathlib.Path:
    default = pathlib.Path(tempfile.gettempdir()) / "sglang_src_backup"
    d = pathlib.Path(os.environ.get(_BACKUP_ENV, str(default)))
    d.mkdir(parents=True, exist_ok=True)
    return d


def _sglang_root() -> pathlib.Path | None:
    spec = importlib.util.find_spec("sglang")
    if spec is None or not spec.submodule_search_locations:
        return None
    return pathlib.Path(list(spec.submodule_search_locations)[0]).resolve()


def _apply(path: pathlib.Path, old: str, new: str, marker: str) -> bool:
    """Replace ``old`` with ``new`` once; skip if ``marker`` already present."""
    src = path.read_text(encoding="utf-8")
    if marker in src:
        print(f"[skip] already patched: {path}")
        return True
    count = src.count(old)
    if count != 1:
        print(f"[warn] {path}: expected 1 match, got {count}")
        return False
    out = src.replace(old, new)
    ast.parse(out)  # syntax-check
    stamp = time.strftime("%Y%m%d_%H%M%S")
    shutil.copy2(path, _backup_dir() / f"{path.name}.{stamp}")
    path.write_text(out, encoding="utf-8")
    print(f"[ok] patched {path}")
    return True


def _patch_v41_indexer_pool(root: pathlib.Path) -> bool:
    f = root / "srt/hardware_backend/npu/dsv4/dsv4_memory_pool.py"
    old = (
        "        device: str,\n"
        "        enable_memory_saver: bool,\n"
        "        global_page_size: Optional[int] = None,\n"
        "    ) -> NPUDeepSeekV4IndexerPool:\n"
    )
    new = (
        "        device: str,\n"
        "        enable_memory_saver: bool,\n"
        "        force_fp4: bool = False,\n"
        "        global_page_size: Optional[int] = None,\n"
        "        index_k_page8: bool = False,\n"
        "    ) -> NPUDeepSeekV4IndexerPool:\n"
        "        # lmcache-ascend: align with base signature; NPU builds the\n"
        "        # int8/fp16 indexer layout and ignores force_fp4.\n"
    )
    return _apply(f, old, new, "force_fp4: bool = False")


def _patch_glm_indexer_cls(root: pathlib.Path) -> bool:
    f = root / "srt/models/deepseek_v2.py"
    old = (
        "                indexer_cls = (\n"
        "                    IndexerKPool if get_dsa_index_kpool(config) > 1 "
        "else Indexer\n"
        "                )\n"
    )
    new = (
        "                # lmcache-ascend: IndexerKPool has no NPU forward;\n"
        "                # Indexer carries DSANPUIndexerMixin.forward_npu.\n"
        "                indexer_cls = (\n"
        "                    IndexerKPool\n"
        "                    if (\n"
        "                        get_dsa_index_kpool(config) > 1\n"
        '                        and not __import__("os").environ.get(\n'
        '                            "LMCACHE_ASCEND_DSA_SINGLE_KPOOL"\n'
        "                        )\n"
        "                    )\n"
        "                    else Indexer\n"
        "                )\n"
    )
    return _apply(f, old, new, "LMCACHE_ASCEND_DSA_SINGLE_KPOOL")


def _patch_dsv4_hc_pre(root: pathlib.Path) -> bool:
    f = root / "srt/models/deepseek_v4.py"
    old = "        if _is_npu:\n            return get_mhc_ops().npu_hc_pre(\n"
    new = (
        "        if _is_npu and not "
        '__import__("os").environ.get("LMCACHE_ASCEND_FORCE_TORCH_HC_PRE"):\n'
        "            return get_mhc_ops().npu_hc_pre(\n"
    )
    return _apply(f, old, new, "LMCACHE_ASCEND_FORCE_TORCH_HC_PRE")


def _patch_conv_dtype(root: pathlib.Path) -> bool:
    f = root / "kernels/ops/mamba/causal_conv1d_triton.py"
    old = "new_conv_state = tl.load(x_ptrs, mask_x, 0.0)"
    new = (
        "new_conv_state = tl.load(x_ptrs, mask_x, 0.0).to("
        "conv_states_ptr.dtype.element_ty)  # lmcache-ascend unify dtype"
    )
    src = f.read_text(encoding="utf-8")
    if ".to(conv_states_ptr.dtype.element_ty)" in src:
        print(f"[skip] already patched: {f}")
        return True
    if src.count(old) < 1:
        print(f"[warn] {f}: pattern not found")
        return False
    out = src.replace(old, new)
    ast.parse(out)
    stamp = time.strftime("%Y%m%d_%H%M%S")
    shutil.copy2(f, _backup_dir() / f"{f.name}.{stamp}")
    f.write_text(out, encoding="utf-8")
    print(f"[ok] patched {f}")
    return True


_PATCHES: list[Callable[[pathlib.Path], bool]] = [
    _patch_v41_indexer_pool,
    _patch_glm_indexer_cls,
    _patch_dsv4_hc_pre,
    _patch_conv_dtype,
]


def apply_all() -> bool:
    root = _sglang_root()
    if root is None:
        print("sglang not importable; nothing to patch")
        return False
    ok = True
    for patch in _PATCHES:
        try:
            ok = patch(root) and ok
        except Exception as exc:  # noqa: BLE001 - report and continue
            print(f"[error] {patch.__name__}: {exc}")
            ok = False
    return ok


if __name__ == "__main__":
    sys.exit(0 if apply_all() else 1)
