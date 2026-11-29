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


def _patch_dsv4_hc_sinkhorn_torch(root: pathlib.Path) -> bool:
    """Route DeepSeek-V4 ``hc_split_sinkhorn`` to a pure-torch reference.

    The upstream kernel is TileLang-only; TileLang has no Ascend NPU backend.
    The branch is env-gated so it stays inert on CUDA builds.
    """
    f = root / "kernels/ops/layernorm/mhc.py"
    old = (
        "def hc_split_sinkhorn(\n"
        "    mixes: torch.Tensor,\n"
        "    hc_scale: torch.Tensor,\n"
        "    hc_base: torch.Tensor,\n"
        "    hc_mult: int = 4,\n"
        "    sinkhorn_iters: int = 20,\n"
        "    eps: float = 1e-6,\n"
        "):\n"
        "    b, s, _ = mixes.size()\n"
        "    if b * s == 0:\n"
    )
    new = (
        "def _lmcache_hc_split_sinkhorn_torch(\n"
        "    mixes, hc_scale, hc_base, hc_mult=4, sinkhorn_iters=20, eps=1e-6\n"
        "):\n"
        "    # lmcache-ascend: pure-torch mirror of hc_split_sinkhorn_kernel.\n"
        "    b, s, _ = mixes.size()\n"
        "    hc = hc_mult\n"
        "    x = mixes.float()\n"
        "    scale = hc_scale.float()\n"
        "    base = hc_base.float()\n"
        "    pre = torch.sigmoid(x[..., :hc] * scale[0] + base[:hc]) + eps\n"
        "    post = 2 * torch.sigmoid(\n"
        "        x[..., hc : 2 * hc] * scale[1] + base[hc : 2 * hc]\n"
        "    )\n"
        "    comb = x[..., 2 * hc :].reshape(b, s, hc, hc) * scale[2] + base[\n"
        "        2 * hc :\n"
        "    ].reshape(hc, hc)\n"
        "    comb = torch.exp(comb - comb.max(dim=-1, keepdim=True).values)\n"
        "    comb = comb / comb.sum(dim=-1, keepdim=True) + eps\n"
        "    comb = comb / (comb.sum(dim=-2, keepdim=True) + eps)\n"
        "    for _ in range(sinkhorn_iters - 1):\n"
        "        comb = comb / (comb.sum(dim=-1, keepdim=True) + eps)\n"
        "        comb = comb / (comb.sum(dim=-2, keepdim=True) + eps)\n"
        "    return (\n"
        "        pre.to(mixes.dtype),\n"
        "        post.to(mixes.dtype),\n"
        "        comb.to(mixes.dtype),\n"
        "    )\n"
        "\n"
        "\n"
        "def hc_split_sinkhorn(\n"
        "    mixes: torch.Tensor,\n"
        "    hc_scale: torch.Tensor,\n"
        "    hc_base: torch.Tensor,\n"
        "    hc_mult: int = 4,\n"
        "    sinkhorn_iters: int = 20,\n"
        "    eps: float = 1e-6,\n"
        "):\n"
        '    if __import__("os").environ.get(\n'
        '        "LMCACHE_ASCEND_TORCH_HC_SINKHORN"\n'
        "    ):\n"
        "        return _lmcache_hc_split_sinkhorn_torch(\n"
        "            mixes, hc_scale, hc_base, hc_mult, sinkhorn_iters, eps\n"
        "        )\n"
        "    b, s, _ = mixes.size()\n"
        "    if b * s == 0:\n"
    )
    return _apply(f, old, new, "LMCACHE_ASCEND_TORCH_HC_SINKHORN")


def _patch_dsv4_mhc_combine_torch(root: pathlib.Path) -> bool:
    """Route DeepSeek-V4 ``mhc_combine`` to a pure-torch reduction on NPU."""
    f = root / "kernels/ops/layernorm/mhc.py"
    old = (
        '    """Fused y[m, h] = sum_k pre[m, k] * x_flat[m, k*H + h]."""\n'
        "    assert x_flat.stride(1) == 1\n"
    )
    new = (
        '    """Fused y[m, h] = sum_k pre[m, k] * x_flat[m, k*H + h]."""\n'
        "    if "
        '__import__("os").environ.get("LMCACHE_ASCEND_TORCH_MHC_COMBINE"):\n'
        "        # lmcache-ascend: torch reduction, Triton kernel is GPU-tuned.\n"
        "        _m = x_flat.shape[0]\n"
        "        _h = x_flat.shape[1] // hc\n"
        "        _y = (pre.unsqueeze(-1) * x_flat.view(_m, hc, _h)).sum(dim=1)\n"
        "        return _y.to(out_dtype)\n"
        "    assert x_flat.stride(1) == 1\n"
    )
    return _apply(f, old, new, "LMCACHE_ASCEND_TORCH_MHC_COMBINE")


def _patch_dsv4_npu_hc_post(root: pathlib.Path) -> bool:
    """Bypass ``torch.ops.custom.npu_hc_post`` (no aclnnHcPost on this CANN)."""
    f = root / "srt/models/deepseek_v4_mhc.py"
    old = (
        "    if _is_npu:\n"
        "        if not is_npu_arch35():\n"
        "            return torch.ops.custom.npu_hc_post(x, residual, post_mix, comb)\n"
    )
    new = (
        "    if _is_npu and "
        '__import__("os").environ.get("LMCACHE_ASCEND_FORCE_TORCH_HC_POST"):\n'
        "        # lmcache-ascend: aclnnHcPost is unavailable; torch reference.\n"
        "        return (\n"
        "            post_mix.unsqueeze(-1) * x.unsqueeze(1)\n"
        "            + (comb.unsqueeze(-1) * residual.unsqueeze(2)).sum(dim=1)\n"
        "        ).type_as(x)\n"
        "    if _is_npu:\n"
        "        if not is_npu_arch35():\n"
        "            return torch.ops.custom.npu_hc_post(x, residual, post_mix, comb)\n"
    )
    return _apply(f, old, new, "LMCACHE_ASCEND_FORCE_TORCH_HC_POST")


def _patch_glm_kda_npu_backend(root: pathlib.Path) -> bool:
    """Route GLM-5.x KDA linear attention to the Ascend backend on NPU.

    Upstream ``build_linear_attn_backend`` wires the Ascend KDA backend for
    ``kimi_linear_config`` models but hard-codes the Triton ``KDAAttnBackend``
    for ``glm5_next_config`` models **even on NPU**. GLM-5.x uses the same KDA
    linear attention, so on Ascend the Triton extend path is taken and its
    ``kda_gate_chunk_cumsum`` kernel fails to compile under triton-ascend
    (``CompilationError ... beta_offsets = i_b*...``). This patch selects the
    Ascend KDA backend (which overrides extend with the sgl-kernel-npu
    ``fused_kda_gate_npu`` path) for GLM-5.x when running on NPU.
    """
    f = root / "srt/layers/attention/attention_registry.py"
    if not os.environ.get("LMCACHE_ASCEND_GLM_ASCEND_KDA"):
        # Experimental: routing GLM-5.x to the Ascend KDA backend gets past the
        # Triton compile failure and the conv dtype, but the Ascend chunk_kda_fwd
        # still rejects GLM's tensor ranks ("q/k/v/g and beta ranks must match
        # layout"). Off by default so the stock path is unchanged; opt in with
        # LMCACHE_ASCEND_GLM_ASCEND_KDA=1 to experiment.
        print("[skip] GLM KDA Ascend backend patch disabled (set LMCACHE_ASCEND_GLM_ASCEND_KDA=1)")
        return True
    old = (
        "        elif glm5_next_config(runner.model_config) is not None:\n"
        "            linear_attn_backend = KDAAttnBackend(runner)\n"
    )
    new = (
        "        elif glm5_next_config(runner.model_config) is not None:\n"
        "            # lmcache-ascend: GLM-5.x uses the same KDA linear attention\n"
        "            # as Kimi; on NPU route to the Ascend KDA backend instead of the\n"
        "            # Triton one (whose chunk-cumsum kernel cannot compile on\n"
        "            # triton-ascend).\n"
        "            if _is_npu:\n"
        "                from sglang.srt.hardware_backend.npu.attention."
        "ascend_kda_backend import (\n"
        "                    AscendKDAAttnBackend,\n"
        "                    AscendKDAHybridLinearAttnBackend,\n"
        "                )\n"
        "                linear_attn_backend = AscendKDAAttnBackend(runner)\n"
        "                hybrid_backend_cls = AscendKDAHybridLinearAttnBackend\n"
        "            else:\n"
        "                linear_attn_backend = KDAAttnBackend(runner)\n"
    )
    return _apply(f, old, new, "lmcache-ascend: GLM-5.x uses the same KDA")


_PATCHES: list[Callable[[pathlib.Path], bool]] = [
    _patch_v41_indexer_pool,
    _patch_glm_indexer_cls,
    _patch_dsv4_hc_pre,
    _patch_conv_dtype,
    _patch_dsv4_hc_sinkhorn_torch,
    _patch_dsv4_mhc_combine_torch,
    _patch_dsv4_npu_hc_post,
    _patch_glm_kda_npu_backend,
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
