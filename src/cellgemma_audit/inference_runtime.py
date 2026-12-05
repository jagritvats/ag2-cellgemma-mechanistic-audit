r"""Explicit, strictly-logged CellGemma-E4B GPU/CPU inference runtime & ExpressionDecoder.

Supports four explicit precision/loading modes (NEVER silently falls back):
  - `bf16_cuda`:             Full unquantized bfloat16 on CUDA (`device_map={"": 0}`).
                             Requires ~15.5 GiB free VRAM; fails loudly if insufficient.
  - `bf16_auto_offload`:     Full unquantized bfloat16 with explicit offload strategy:
                               * `cpu_resident` (default): Entire model in CPU RAM in bf16
                                 (~15.3 GiB RSS, 0 GiB VRAM, zero disk offload, zero PCIe
                                 weight thrashing; exact unquantized reference).
                               * `hf_auto`: Standard HF `device_map="auto"` with `max_memory`
                                 and disk `offload_folder` on `E:\research\offload_cache`.
  - `nf4_4bit_cuda`:         Pure CUDA 4-bit NF4 (`device_map={"": 0}`). Note: `nn.Embedding`
                             tables (`embed_tokens_per_layer` 5.65 GiB + `embed_tokens`
                             1.35 GiB) are NOT quantized by bitsandbytes, so pure CUDA NF4
                             still requires ~9.5 GiB free VRAM.
  - `nf4_4bit_auto_offload`: 4-bit NF4 with explicit offload strategy:
                               * `ple_cpu_resident` (default): Pins `embed_tokens_per_layer`
                                 (5.65 GiB), `embed_tokens` (1.35 GiB), and tied `lm_head`
                                 natively on CPU (avoiding Accelerate's pathological 6.07 GB
                                 PCIe weight copy per token) while keeping all 42 NF4
                                 transformer layers 100% resident on `cuda:0` (~2.03 GiB
                                 static / ~2.68 GiB peak VRAM, ~6.25 tok/s on RTX 5070 Ti).
                               * `hf_auto`: Standard HF `device_map="auto"` with `max_memory`
                                 and `offload_folder`.

All Hugging Face caches and offload caches live strictly on `E:\research\`.
"""
from __future__ import annotations

import gc
import json
import os
import time
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any, Literal, Mapping, Sequence

# Ensure HF caches stay on E:\research\ before transformers/hub imports
os.environ.setdefault("HF_HOME", r"E:\research\hf_cache")
os.environ.setdefault("HF_HUB_CACHE", r"E:\research\hf_cache\hub")
os.environ.setdefault("HF_HUB_DISABLE_SYMLINKS_WARNING", "1")

import numpy as np
import psutil
import safetensors.torch
import torch
from accelerate.hooks import remove_hook_from_module
from torch import nn
from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig

from cellgemma_audit.prompt_builder import (
    build_prompt,
    compute_mean_shift_baseline,
    parse_genes,
    wrap_gemma4_turn,
)

MODEL_ID = "google/cellgemma-e4b"
DEFAULT_HF_CACHE = Path(os.environ.get("HF_HUB_CACHE", r"E:\research\hf_cache\hub"))
DEFAULT_OFFLOAD_DIR = Path(r"E:\research\offload_cache")
DEFAULT_ASSETS_DIR = Path(r"D:\dev\research\ag2_cellgemma\data\cellgemma_assets")

PrecisionMode = Literal[
    "bf16_cuda",
    "bf16_auto_offload",
    "nf4_4bit_cuda",
    "nf4_4bit_auto_offload",
]

OffloadStrategy = Literal["auto_default", "ple_cpu_resident", "cpu_resident", "hf_auto"]

PLE_LINEAR_MODULES: tuple[str, ...] = (
    "per_layer_model_projection",
    "per_layer_input_gate",
    "per_layer_projection",
)


# ---------------------------------------------------------------------------
# Diagnostics & structured telemetry dataclasses
# ---------------------------------------------------------------------------


def snapshot_memory() -> dict[str, Any]:
    """Capture process RSS, system RAM availability, and CUDA memory stats."""
    proc = psutil.Process(os.getpid())
    vm = psutil.virtual_memory()
    info: dict[str, Any] = {
        "proc_rss_gib": round(proc.memory_info().rss / 1024**3, 3),
        "sys_ram_total_gib": round(vm.total / 1024**3, 3),
        "sys_ram_avail_gib": round(vm.available / 1024**3, 3),
        "sys_ram_used_pct": round(float(vm.percent), 1),
    }
    if torch.cuda.is_available():
        try:
            torch.cuda.init()
            free_b, total_b = torch.cuda.mem_get_info(0)
            info["cuda_alloc_gib"] = round(torch.cuda.memory_allocated(0) / 1024**3, 3)
            info["cuda_reserved_gib"] = round(torch.cuda.memory_reserved(0) / 1024**3, 3)
            info["cuda_peak_alloc_gib"] = round(torch.cuda.max_memory_allocated(0) / 1024**3, 3)
            info["cuda_mem_get_info_free_gib"] = round(free_b / 1024**3, 3)
            info["cuda_total_gib"] = round(total_b / 1024**3, 3)
        except Exception as exc:
            info["cuda_mem_error"] = str(exc)
    return info


def get_environment_metadata() -> dict[str, Any]:
    """Return exact versions of torch, CUDA, transformers, accelerate, bitsandbytes."""
    import accelerate
    import bitsandbytes as bnb
    import transformers

    meta: dict[str, Any] = {
        "torch_version": torch.__version__,
        "cuda_version": torch.version.cuda,
        "cuda_available": bool(torch.cuda.is_available()),
        "transformers_version": transformers.__version__,
        "accelerate_version": accelerate.__version__,
        "bitsandbytes_version": bnb.__version__,
    }
    if torch.cuda.is_available():
        meta["gpu_name"] = torch.cuda.get_device_name(0)
        meta["gpu_compute_capability"] = list(torch.cuda.get_device_capability(0))
    return meta


@dataclass
class LoadReport:
    model_id: str
    precision_mode: str
    offload_strategy: str
    skip_ple_projections: bool
    quantization_config: dict[str, Any] | None
    max_memory: dict[str, str] | None
    device_map_counts: dict[str, int]
    device_map_full: dict[str, str]
    linear4bit_count: int
    linear_unquantized_count: int
    load_time_s: float
    mem_before: dict[str, Any]
    mem_after_load: dict[str, Any]
    environment: dict[str, Any]
    notes: list[str] = field(default_factory=list)

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass
class GenerationResult:
    raw_text: str
    prompt_n_tokens: int
    generated_n_tokens: int
    elapsed_s: float
    tok_per_s: float
    stopped_by_eos: bool
    temperature: float
    do_sample: bool
    max_new_tokens: int
    seed: int | None
    precision_mode: str
    offload_strategy: str
    mem_after: dict[str, Any]

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


# ---------------------------------------------------------------------------
# Exact PyTorch ExpressionDecoder (matches README.md lines 144-275)
# ---------------------------------------------------------------------------


class ExpressionDecoder(nn.Module):
    """Exact CellGemma MLP ExpressionDecoder from data/cellgemma_assets/README.md."""

    def __init__(
        self,
        input_dim: int,
        hidden_dims: Sequence[int],
        max_exp_arg: float = 88.0,
    ) -> None:
        super().__init__()
        self.input_dim = int(input_dim)
        self.hidden_dims = tuple(int(h) for h in hidden_dims)
        self.max_exp_arg = float(max_exp_arg)
        self.bn0 = nn.BatchNorm1d(self.input_dim + 1)
        layers: list[nn.Module] = [self.bn0]
        d = self.input_dim + 1
        for h in self.hidden_dims:
            layers += [nn.Linear(d, h), nn.ReLU()]
            d = h
        self.mlp = nn.Sequential(*layers, nn.Linear(d, 1))

    def forward(
        self,
        features: torch.Tensor,
        control_expression: torch.Tensor,
    ) -> torch.Tensor:
        eps = 1e-6
        ctrl = control_expression.view(-1, 1)
        x = self.mlp(torch.cat([features, ctrl], dim=1))
        ctrl_safe = ctrl - torch.where(x >= 0, eps, -eps)
        exp_term = (x / ctrl_safe).clamp(max=self.max_exp_arg)
        neg_delta = ctrl_safe * (torch.exp(exp_term) - 1.0)
        return torch.where(x > 0, x, neg_delta) + eps


def _find_cached_snapshot(hf_cache_dir: Path = DEFAULT_HF_CACHE) -> Path | None:
    snap_root = hf_cache_dir / "models--google--cellgemma-e4b" / "snapshots"
    if not snap_root.exists():
        return None
    snaps = sorted([p for p in snap_root.iterdir() if p.is_dir()])
    return snaps[-1] if snaps else None


def load_decoder(
    dataset: str,
    *,
    assets_dir: Path = DEFAULT_ASSETS_DIR,
    hf_cache_dir: Path = DEFAULT_HF_CACHE,
) -> tuple[ExpressionDecoder, dict[str, float]]:
    """Load the named ExpressionDecoder and its mean_delta_global dict from local disk."""
    cfg_path = assets_dir / "decoders" / dataset / "config.json"
    md_path = assets_dir / "decoders" / dataset / "mean_delta_global.json"
    weights_path = assets_dir / "decoders" / dataset / "model.safetensors"

    if not weights_path.exists():
        snap = _find_cached_snapshot(hf_cache_dir)
        if snap is not None and (snap / "decoders" / dataset / "model.safetensors").exists():
            weights_path = snap / "decoders" / dataset / "model.safetensors"
    if not weights_path.exists():
        raise FileNotFoundError(
            f"Could not find model.safetensors for decoder {dataset!r} in {assets_dir} or {hf_cache_dir}."
        )

    cfg = json.loads(cfg_path.read_text(encoding="utf-8"))
    mean_deltas = json.loads(md_path.read_text(encoding="utf-8"))
    decoder = ExpressionDecoder(cfg["input_dim"], cfg["hidden_dims"])
    decoder.load_state_dict(safetensors.torch.load_file(str(weights_path)))
    return decoder.eval(), mean_deltas


def reconstruct_expression(
    text: str,
    genes: Sequence[str],
    ctrl_expr: np.ndarray,
    baseline: np.ndarray,
    decoder: ExpressionDecoder,
) -> dict[str, Any]:
    """Decode CellGemma `+GENE / -GENE` text into continuous expression and LFC vectors.

    Matches README.md lines 253-275 exactly.
    """
    genes_up = [g.upper() for g in genes]
    gene_to_idx = {g: i for i, g in enumerate(genes_up)}
    up, down = parse_genes(text, gene_to_idx)

    ctrl = np.asarray(ctrl_expr, dtype=np.float32)
    base = np.asarray(baseline, dtype=np.float32)
    residual_vec = np.zeros_like(base, dtype=np.float32)

    if up or down:
        task_oh = [0.0] * 7 + [1.0]  # mean_global residual task
        feats: list[list[float]] = []
        ctrl_vals: list[float] = []
        idxs: list[int] = []
        for is_up, g_list in ((1.0, up), (0.0, down)):
            for rank, g in enumerate(g_list):
                idx = gene_to_idx[g]
                feats.append([is_up, float(rank), float(len(up)), float(len(down))] + task_oh)
                ctrl_vals.append(float(base[idx]))
                idxs.append(idx)
        with torch.no_grad():
            deltas = decoder(
                torch.tensor(feats, dtype=torch.float32),
                torch.tensor(ctrl_vals, dtype=torch.float32),
            )
        residual_vec[idxs] = deltas.cpu().numpy().flatten().astype(np.float32)

    predicted_expr = (base + residual_vec).astype(np.float32)
    predicted_lfc = (predicted_expr - ctrl).astype(np.float32)
    return {
        "up_genes": up,
        "down_genes": down,
        "n_up": len(up),
        "n_down": len(down),
        "residual_vec": residual_vec,
        "predicted_expr": predicted_expr,
        "predicted_lfc": predicted_lfc,
    }


# ---------------------------------------------------------------------------
# CPU-resident embedding pinning helper (fixes Accelerate PLE offload bug)
# ---------------------------------------------------------------------------


def _pin_module_cpu_resident(mod: nn.Module, output_device: torch.device) -> None:
    """Materialize an Accelerate CPU-offloaded module directly onto CPU RAM and wrap
    its forward() to transfer ONLY tiny lookup outputs to `output_device`.

    Why this is required on Gemma 4 E4B:
      `model.embed_tokens_per_layer` is 6.07 GB (282,240 x 10,752 bf16).
      When Accelerate dispatches it to "cpu" via `AlignDevicesHook(execution_device=0, offload=True)`,
      Accelerate copies all 6.07 GB across PCIe/WDDM on EVERY generated token (~0.08 tok/s).
      Running the embedding lookup natively on CPU moves only 21 KB/token to GPU (>60x speedup).
    """
    hook = getattr(mod, "_hf_hook", None)
    if hook is not None and getattr(hook, "weights_map", None) is not None:
        for pname, pval in list(mod._parameters.items()):
            if pval is not None and pval.device.type == "meta":
                mod._parameters[pname] = nn.Parameter(
                    hook.weights_map[pname].to("cpu"), requires_grad=False
                )
        for bname, bval in list(mod._buffers.items()):
            if bval is not None and bval.device.type == "meta":
                mod._buffers[bname] = hook.weights_map[bname].to("cpu")
    if hook is not None:
        remove_hook_from_module(mod)
    mod.to("cpu")

    orig_forward = mod.forward

    def _cpu_resident_forward(x: Any, *args: Any, **kwargs: Any) -> Any:
        x_cpu = x.to("cpu") if isinstance(x, torch.Tensor) else x
        out_cpu = orig_forward(x_cpu, *args, **kwargs)
        if isinstance(out_cpu, torch.Tensor):
            return out_cpu.to(output_device, non_blocking=True)
        return out_cpu

    mod.forward = _cpu_resident_forward  # type: ignore[method-assign]


# ---------------------------------------------------------------------------
# Main Runtime Class
# ---------------------------------------------------------------------------


class CellGemmaRuntime:
    """Explicitly-configured CellGemma-E4B inference runtime with strict logging."""

    def __init__(
        self,
        precision_mode: PrecisionMode = "nf4_4bit_auto_offload",
        *,
        offload_strategy: OffloadStrategy = "auto_default",
        skip_ple_projections: bool = True,
        max_gpu_gib: float = 2.5,
        max_cpu_gib: float = 16.0,
        model_id: str = MODEL_ID,
        hf_cache_dir: Path = DEFAULT_HF_CACHE,
        offload_dir: Path = DEFAULT_OFFLOAD_DIR,
        local_files_only: bool = True,
    ) -> None:
        self.precision_mode: PrecisionMode = precision_mode
        self.model_id = model_id
        self.hf_cache_dir = Path(hf_cache_dir)
        self.offload_dir = Path(offload_dir)
        self.local_files_only = local_files_only
        self.skip_ple_projections = bool(skip_ple_projections)
        self.max_gpu_gib = float(max_gpu_gib)
        self.max_cpu_gib = float(max_cpu_gib)

        if offload_strategy == "auto_default":
            if precision_mode == "nf4_4bit_auto_offload":
                self.offload_strategy: str = "ple_cpu_resident"
            elif precision_mode == "bf16_auto_offload":
                self.offload_strategy = "cpu_resident"
            else:
                self.offload_strategy = "none"
        else:
            self.offload_strategy = offload_strategy

        self.tokenizer: Any = None
        self.model: Any = None
        self.input_device: torch.device = torch.device("cpu")
        self.eot_token_id: int = -1
        self.load_report: LoadReport | None = None

    def load(self) -> LoadReport:
        """Load tokenizer and model strictly in the requested precision_mode."""
        if torch.cuda.is_available():
            torch.cuda.init()
            torch.cuda.reset_peak_memory_stats(0)

        mem_before = snapshot_memory()
        env_meta = get_environment_metadata()

        self.tokenizer = AutoTokenizer.from_pretrained(
            self.model_id,
            cache_dir=str(self.hf_cache_dir),
            local_files_only=self.local_files_only,
        )
        self.eot_token_id = int(self.tokenizer.convert_tokens_to_ids("<turn|>"))

        notes: list[str] = []
        max_memory: dict[str, str] | None = None
        bnb_cfg: BitsAndBytesConfig | None = None
        bnb_cfg_dict: dict[str, Any] | None = None

        t0 = time.perf_counter()

        if self.precision_mode == "bf16_cuda":
            if not torch.cuda.is_available():
                raise RuntimeError("precision_mode='bf16_cuda' requires CUDA, but CUDA is unavailable.")
            self.model = AutoModelForCausalLM.from_pretrained(
                self.model_id,
                cache_dir=str(self.hf_cache_dir),
                local_files_only=self.local_files_only,
                dtype=torch.bfloat16,
                device_map={"": 0},
                low_cpu_mem_usage=True,
            ).eval()
            self.input_device = torch.device("cuda:0")

        elif self.precision_mode == "bf16_auto_offload":
            if self.offload_strategy == "cpu_resident":
                self.model = AutoModelForCausalLM.from_pretrained(
                    self.model_id,
                    cache_dir=str(self.hf_cache_dir),
                    local_files_only=self.local_files_only,
                    dtype=torch.bfloat16,
                    device_map={"": "cpu"},
                    low_cpu_mem_usage=True,
                ).eval()
                self.input_device = torch.device("cpu")
                notes.append(
                    "Unquantized bf16 loaded natively on CPU RAM (zero quantization, zero disk offload)."
                )
            elif self.offload_strategy == "hf_auto":
                self.offload_dir.mkdir(parents=True, exist_ok=True)
                max_memory = {0: f"{self.max_gpu_gib:.2f}GiB", "cpu": f"{self.max_cpu_gib:.2f}GiB"}
                self.model = AutoModelForCausalLM.from_pretrained(
                    self.model_id,
                    cache_dir=str(self.hf_cache_dir),
                    local_files_only=self.local_files_only,
                    dtype=torch.bfloat16,
                    device_map="auto",
                    max_memory=max_memory,
                    offload_folder=str(self.offload_dir / "bf16_hf_auto"),
                    offload_state_dict=True,
                    low_cpu_mem_usage=True,
                ).eval()
                first_dev = next(iter(self.model.hf_device_map.values()))
                self.input_device = (
                    torch.device(f"cuda:{first_dev}") if isinstance(first_dev, int) else torch.device(first_dev)
                )
                notes.append("Standard HF device_map='auto' bf16 offload.")
            else:
                raise ValueError(
                    f"Unsupported offload_strategy={self.offload_strategy!r} for bf16_auto_offload."
                )

        elif self.precision_mode == "nf4_4bit_cuda":
            if not torch.cuda.is_available():
                raise RuntimeError("precision_mode='nf4_4bit_cuda' requires CUDA.")
            skip_mods = ["lm_head", "embed_tokens", "embed_tokens_per_layer"]
            if self.skip_ple_projections:
                skip_mods.extend(PLE_LINEAR_MODULES)
            bnb_cfg = BitsAndBytesConfig(
                load_in_4bit=True,
                bnb_4bit_quant_type="nf4",
                bnb_4bit_use_double_quant=True,
                bnb_4bit_compute_dtype=torch.bfloat16,
                llm_int8_skip_modules=skip_mods,
            )
            bnb_cfg_dict = bnb_cfg.to_dict()
            self.model = AutoModelForCausalLM.from_pretrained(
                self.model_id,
                cache_dir=str(self.hf_cache_dir),
                local_files_only=self.local_files_only,
                quantization_config=bnb_cfg,
                device_map={"": 0},
                low_cpu_mem_usage=True,
            ).eval()
            self.input_device = torch.device("cuda:0")

        elif self.precision_mode == "nf4_4bit_auto_offload":
            if not torch.cuda.is_available():
                raise RuntimeError("precision_mode='nf4_4bit_auto_offload' requires CUDA.")
            skip_mods = ["lm_head", "embed_tokens", "embed_tokens_per_layer"]
            if self.skip_ple_projections:
                skip_mods.extend(PLE_LINEAR_MODULES)
            bnb_cfg = BitsAndBytesConfig(
                load_in_4bit=True,
                bnb_4bit_quant_type="nf4",
                bnb_4bit_use_double_quant=True,
                bnb_4bit_compute_dtype=torch.bfloat16,
                llm_int8_enable_fp32_cpu_offload=True,
                llm_int8_skip_modules=skip_mods,
            )
            bnb_cfg_dict = bnb_cfg.to_dict()

            if self.offload_strategy == "ple_cpu_resident":
                custom_map: dict[str, Any] = {
                    "model.embed_tokens": "cpu",
                    "model.embed_tokens_per_layer": "cpu",
                    "model.per_layer_model_projection": 0,
                    "model.per_layer_projection_norm": 0,
                    "model.norm": 0,
                    "lm_head": "cpu",
                }
                for i in range(42):
                    custom_map[f"model.layers.{i}"] = 0
                max_memory = {0: f"{self.max_gpu_gib:.2f}GiB", "cpu": f"{self.max_cpu_gib:.2f}GiB"}
                self.model = AutoModelForCausalLM.from_pretrained(
                    self.model_id,
                    cache_dir=str(self.hf_cache_dir),
                    local_files_only=self.local_files_only,
                    quantization_config=bnb_cfg,
                    device_map=custom_map,
                    low_cpu_mem_usage=True,
                ).eval()

                # Pin giant PLE (5.65 GiB) + tied embed_tokens/lm_head (1.35 GiB) natively on CPU
                _pin_module_cpu_resident(self.model.model.embed_tokens, torch.device("cuda:0"))
                _pin_module_cpu_resident(self.model.model.embed_tokens_per_layer, torch.device("cuda:0"))
                if getattr(self.model.lm_head, "_hf_hook", None) is not None:
                    remove_hook_from_module(self.model.lm_head)
                self.model.lm_head._parameters["weight"] = self.model.model.embed_tokens.weight
                orig_lm_head = self.model.lm_head.forward

                def _lm_head_cpu_forward(x: torch.Tensor) -> torch.Tensor:
                    return orig_lm_head(x.to("cpu")).to("cuda:0", non_blocking=True)

                self.model.lm_head.forward = _lm_head_cpu_forward  # type: ignore[method-assign]
                torch.cuda.empty_cache()
                self.input_device = torch.device("cuda:0")
                notes.append(
                    "CPU-resident PLE/embed_tokens/lm_head (7.0 GiB CPU RAM, zero PCIe weight copy); "
                    "all 42 NF4 decoder layers resident on cuda:0."
                )
            elif self.offload_strategy == "hf_auto":
                self.offload_dir.mkdir(parents=True, exist_ok=True)
                max_memory = {0: f"{self.max_gpu_gib:.2f}GiB", "cpu": f"{self.max_cpu_gib:.2f}GiB"}
                self.model = AutoModelForCausalLM.from_pretrained(
                    self.model_id,
                    cache_dir=str(self.hf_cache_dir),
                    local_files_only=self.local_files_only,
                    quantization_config=bnb_cfg,
                    device_map="auto",
                    max_memory=max_memory,
                    offload_folder=str(self.offload_dir / "nf4_hf_auto"),
                    offload_state_dict=True,
                    low_cpu_mem_usage=True,
                ).eval()
                first_dev = next(iter(self.model.hf_device_map.values()))
                self.input_device = (
                    torch.device(f"cuda:{first_dev}") if isinstance(first_dev, int) else torch.device(first_dev)
                )
                notes.append("Standard HF device_map='auto' NF4 offload.")
            else:
                raise ValueError(
                    f"Unsupported offload_strategy={self.offload_strategy!r} for nf4_4bit_auto_offload."
                )
        else:
            raise ValueError(f"Unknown precision_mode: {self.precision_mode!r}")

        load_time_s = time.perf_counter() - t0
        mem_after = snapshot_memory()

        dmap_raw = getattr(self.model, "hf_device_map", {}) or {}
        dmap_full = {str(k): str(v) for k, v in dmap_raw.items()}
        dmap_counts: dict[str, int] = {}
        for v in dmap_full.values():
            dmap_counts[v] = dmap_counts.get(v, 0) + 1

        n_4bit = sum(1 for _, m in self.model.named_modules() if type(m).__name__ == "Linear4bit")
        n_lin = sum(1 for _, m in self.model.named_modules() if type(m).__name__ == "Linear")

        max_mem_str = {str(k): str(v) for k, v in max_memory.items()} if max_memory else None
        self.load_report = LoadReport(
            model_id=self.model_id,
            precision_mode=self.precision_mode,
            offload_strategy=self.offload_strategy,
            skip_ple_projections=self.skip_ple_projections,
            quantization_config=bnb_cfg_dict,
            max_memory=max_mem_str,
            device_map_counts=dmap_counts,
            device_map_full=dmap_full,
            linear4bit_count=n_4bit,
            linear_unquantized_count=n_lin,
            load_time_s=round(load_time_s, 3),
            mem_before=mem_before,
            mem_after_load=mem_after,
            environment=env_meta,
            notes=notes,
        )
        return self.load_report

    def generate(
        self,
        prompt: str,
        *,
        temperature: float = 0.0,
        max_new_tokens: int = 256,
        seed: int | None = 42,
        already_wrapped: bool = False,
    ) -> GenerationResult:
        """Generate CellGemma `+GENE / -GENE` tokens with strict logging and exact Gemma 4 turn format."""
        if self.model is None or self.tokenizer is None:
            raise RuntimeError("Model not loaded. Call runtime.load() first.")

        wrapped = prompt if already_wrapped else wrap_gemma4_turn(prompt)
        inputs = self.tokenizer(wrapped, return_tensors="pt", add_special_tokens=False)
        prompt_n_tokens = int(inputs["input_ids"].shape[1])
        inputs_dev = {k: v.to(self.input_device) for k, v in inputs.items()}

        do_sample = temperature > 0.0
        if seed is not None:
            torch.manual_seed(seed)
            if torch.cuda.is_available():
                torch.cuda.manual_seed_all(seed)

        gen_kwargs: dict[str, Any] = {
            "max_new_tokens": int(max_new_tokens),
            "do_sample": do_sample,
            "pad_token_id": self.tokenizer.pad_token_id,
            "eos_token_id": [self.tokenizer.eos_token_id, self.eot_token_id],
        }
        if do_sample:
            gen_kwargs["temperature"] = float(temperature)

        t0 = time.perf_counter()
        with torch.no_grad():
            outputs = self.model.generate(**inputs_dev, **gen_kwargs)
        elapsed_s = time.perf_counter() - t0

        gen_ids = outputs[0, prompt_n_tokens:]
        gen_n_tokens = int(gen_ids.shape[0])
        last_id = int(gen_ids[-1].item()) if gen_n_tokens > 0 else -1
        stopped_by_eos = last_id in (int(self.tokenizer.eos_token_id), self.eot_token_id)

        raw_text = self.tokenizer.decode(gen_ids, skip_special_tokens=True).strip()
        return GenerationResult(
            raw_text=raw_text,
            prompt_n_tokens=prompt_n_tokens,
            generated_n_tokens=gen_n_tokens,
            elapsed_s=round(elapsed_s, 3),
            tok_per_s=round(gen_n_tokens / elapsed_s, 4) if elapsed_s > 0 else 0.0,
            stopped_by_eos=stopped_by_eos,
            temperature=float(temperature),
            do_sample=do_sample,
            max_new_tokens=int(max_new_tokens),
            seed=seed,
            precision_mode=self.precision_mode,
            offload_strategy=self.offload_strategy,
            mem_after=snapshot_memory(),
        )

    def unload(self) -> None:
        """Free GPU VRAM and CPU RAM cleanly."""
        self.model = None
        self.tokenizer = None
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()


# ---------------------------------------------------------------------------
# Built-in 1-prompt Panobinostat README probe CLI
# ---------------------------------------------------------------------------


def build_readme_panobinostat_prompt(assets_dir: Path = DEFAULT_ASSETS_DIR) -> dict[str, Any]:
    """Build the exact README.md Panobinostat (tahoe cell 0) prompt."""
    controls = json.loads((assets_dir / "controls_sample.json").read_text(encoding="utf-8"))["tahoe"]
    mean_deltas = json.loads(
        (assets_dir / "decoders" / "tahoe" / "mean_delta_global.json").read_text(encoding="utf-8")
    )
    genes = [g.upper() for g in controls["genes"]]
    ctrl_expr = np.array(controls["cells"][0]["expression"], dtype=np.float32)
    baseline = compute_mean_shift_baseline(ctrl_expr, genes, mean_deltas)
    pert_text = (
        "Drug name: Panobinostat\n"
        "Drug SMILES: Cc1[nH]c2ccccc2c1CCNCc1ccc(/C=C/C(=O)NO)cc1\n"
        "Concentration: 0.5 uM"
    )
    prompt = build_prompt(pert_text, genes, ctrl_expr, baseline)
    return {
        "dataset": "tahoe",
        "cell_idx": 0,
        "perturbation_text": pert_text,
        "genes": genes,
        "ctrl_expr": ctrl_expr,
        "baseline": baseline,
        "prompt": prompt,
    }


def main() -> None:
    import argparse

    parser = argparse.ArgumentParser(description="Run 1-prompt Panobinostat probe with CellGemmaRuntime.")
    parser.add_argument(
        "--precision-mode",
        choices=["bf16_cuda", "bf16_auto_offload", "nf4_4bit_cuda", "nf4_4bit_auto_offload"],
        default="nf4_4bit_auto_offload",
    )
    parser.add_argument(
        "--offload-strategy",
        choices=["auto_default", "ple_cpu_resident", "cpu_resident", "hf_auto"],
        default="auto_default",
    )
    parser.add_argument("--no-skip-ple-proj", action="store_true")
    parser.add_argument("--max-new-tokens", type=int, default=128)
    parser.add_argument("--skip-sampled", action="store_true")
    parser.add_argument("--out", type=str, default=None)
    args = parser.parse_args()

    probe_case = build_readme_panobinostat_prompt()
    rt = CellGemmaRuntime(
        precision_mode=args.precision_mode,
        offload_strategy=args.offload_strategy,
        skip_ple_projections=not args.no_skip_ple_proj,
    )
    load_rep = rt.load()
    print(
        f"Loaded {load_rep.precision_mode} ({load_rep.offload_strategy}) in {load_rep.load_time_s}s | "
        f"4bit={load_rep.linear4bit_count} bf16={load_rep.linear_unquantized_count} | "
        f"VRAM={load_rep.mem_after_load.get('cuda_alloc_gib')}GiB RSS={load_rep.mem_after_load['proc_rss_gib']}GiB",
        flush=True,
    )

    greedy = rt.generate(probe_case["prompt"], temperature=0.0, max_new_tokens=args.max_new_tokens, seed=42)
    print(
        f"[GREEDY] {greedy.generated_n_tokens} tok in {greedy.elapsed_s}s ({greedy.tok_per_s} tok/s) "
        f"peak_vram={greedy.mem_after.get('cuda_peak_alloc_gib')}GiB\n  {greedy.raw_text}",
        flush=True,
    )

    sampled = None
    if not args.skip_sampled:
        sampled = rt.generate(probe_case["prompt"], temperature=0.7, max_new_tokens=args.max_new_tokens, seed=42)
        print(
            f"[T=0.7]  {sampled.generated_n_tokens} tok in {sampled.elapsed_s}s ({sampled.tok_per_s} tok/s) "
            f"peak_vram={sampled.mem_after.get('cuda_peak_alloc_gib')}GiB\n  {sampled.raw_text}",
            flush=True,
        )

    decoder, _ = load_decoder("tahoe")
    dec_g = reconstruct_expression(
        greedy.raw_text, probe_case["genes"], probe_case["ctrl_expr"], probe_case["baseline"], decoder
    )
    out_obj = {
        "load_report": load_rep.to_dict(),
        "greedy": greedy.to_dict(),
        "greedy_decoded_summary": {
            "n_up": dec_g["n_up"],
            "n_down": dec_g["n_down"],
            "up_top10": dec_g["up_genes"][:10],
            "down_top10": dec_g["down_genes"][:10],
            "residual_l2": round(float(np.linalg.norm(dec_g["residual_vec"])), 4),
            "predicted_lfc_l2": round(float(np.linalg.norm(dec_g["predicted_lfc"])), 4),
        },
        "sampled_t07": sampled.to_dict() if sampled is not None else None,
    }
    if args.out:
        out_path = Path(args.out)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        out_path.write_text(json.dumps(out_obj, indent=2), encoding="utf-8")
        print(f"Saved probe result to {out_path}", flush=True)
    rt.unload()


if __name__ == "__main__":
    main()
