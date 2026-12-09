"""Kuantisasi int8 weight-only untuk ``nn.Linear`` (mode hemat RAM ``LOW_MEMORY=1``). Modul ini butuh torch.

Dipakai ``tts_engine.VoxCPMEngine`` SETELAH model VoxCPM2 selesai dimuat. Setiap ``nn.Linear`` di dalam
submodul yang dipilih (scope ``lm``: ``base_lm`` + ``residual_lm``; scope ``all``: juga ``feat_encoder`` +
``feat_decoder``) diganti ``Int8WeightOnlyLinear``:

- bobot W [out, in] disimpan sebagai ``qweight`` int8 dengan satu skala simetris per kanal output
  (``scales`` [out], dtype bobot asli, mis. bfloat16): W ~= qweight * scales[:, None];
- bias tetap dalam dtype aktivasi; aktivasi tetap bf16/fp32 (hanya bobot yang int8);
- layer diproses satu per satu dan bobot aslinya langsung dilepas, sehingga RAM turun bertahap tanpa puncak
  tambahan (pemanggil menjalankan gc + ``malloc_trim`` lewat parameter ``release``).

Forward memakai kernel CPU ``torch.ops.aten._weight_int8pack_mm(x2d, qweight, scales)`` bila tersedia dan
aman, selain itu dequantisasi on-the-fly (``F.linear(x, qweight.to(x.dtype)) * scales``).

Syarat op (torch 2.10 = 2.15): A 2-D dengan stride terakhir 1, dtype A == dtype scales (bf16 / fp32 / fp16), mat2
int8 [N, K] bersambung, scales 1-D [N]; pelanggaran dtype/dimensi -> RuntimeError biasa. K dan alamat memori TIDAK
dicek op. Batas kernel per kapabilitas CPU (sumber ``int8mm_kernel.cpp``, identik di torch 2.10 dan 2.15):

- x86 DEFAULT (tanpa AVX2+FMA): versi skalar tanpa batas K/alamat, tetapi lebih lambat dari dequantisasi (bf16
  sekitar 3x untuk 300 baris), jadi jalur cepat tidak dipakai (``fast_kernel_available``);
- x86 AVX2, bf16: K kelipatan 8 dan setiap baris A sejajar 16 byte;
- x86 AVX512, bf16 (juga CPU AVX512-BF16/AMX: tidak ada jalur khusus): K kelipatan 16, setiap baris A sejajar
  32 byte, setiap baris B (``qweight``) sejajar 16 byte;
- aarch64 (NEON, semua kapabilitas): K kelipatan 8;
- fp32/fp16 di x86: versi skalar, tanpa batas.

Pelanggaran membuat proses CRASH (segfault) atau hasilnya SALAH tanpa error, dan mana yang terjadi tergantung
jumlah baris M (diukur di AVX2: K bukan kelipatan 8 -> M=1 salah, M=7/300 crash; aktivasi bergeser 2/4/8 byte ->
crash). Guard modul ini (K kelipatan ``FAST_K_MULTIPLE``, A dan ``qweight`` bersambung dan sejajar ``ALIGN_BYTES``;
input lain disalin dulu ke buffer baru) SENGAJA lebih ketat dari semua varian. JANGAN dilonggarkan berdasarkan uji
di CPU AVX2: varian AVX512 (umum di CPU VPS) lebih ketat dan belum pernah dijalankan di mesin pengembang. Sebelum
model dimuat, tts_engine menjalankan ``python int8_quant.py --selftest`` di proses terpisah (``kernel_selftest``,
bentuk produksi): bila kernel crash di CPU itu, hanya proses uji yang mati dan jalur cepat dimatikan.

Kecepatan (i3-1220P AVX2, 4 thread): bf16 kernel lebih cepat dari ``F.linear`` bf16 biasa (sekitar 1,2x untuk 1
baris, 2,6x untuk 300 baris). fp32: kernelnya skalar (2-16x lebih lambat dari ``F.linear`` fp32 untuk >= 2 baris),
jadi untuk fp32 jalur cepat hanya dipakai bila input 1 baris (langkah decode).
"""

from __future__ import annotations

import json
import logging
import math
import platform
import sys
import time
from dataclasses import dataclass, field
from typing import Any, Callable

import torch
import torch.nn.functional as F
from torch import nn

logger = logging.getLogger("tts.int8")

__all__ = [
    "SCOPES",
    "FAST_DTYPES",
    "FAST_MAX_ROWS",
    "FAST_K_MULTIPLE",
    "ALIGN_BYTES",
    "VECTOR_CAPABILITIES",
    "SELFTEST_MARKER",
    "QuantStats",
    "Int8WeightOnlyLinear",
    "fast_kernel_available",
    "kernel_selftest",
    "quantize_weight",
    "quantize_linear_layers",
    "quantize_model",
]

# Submodul VoxCPM2Model yang dikuantisasi per scope.
SCOPES: dict[str, tuple[str, ...]] = {
    "lm": ("base_lm", "residual_lm"),
    "all": ("base_lm", "residual_lm", "feat_encoder", "feat_decoder"),
}
FAST_DTYPES = (torch.bfloat16, torch.float32)
# Baris input maksimum untuk jalur cepat per dtype (None = tanpa batas). Kernel fp32 skalar: hanya 1 baris.
FAST_MAX_ROWS: dict[torch.dtype, int | None] = {torch.bfloat16: None, torch.float32: 1}
# Syarat jalur cepat, sengaja lebih ketat dari semua varian kernel (lihat docstring modul): K kelipatan 64 dan
# alamat A serta qweight sejajar 64 byte (bobot LM VoxCPM2: K = 2048 / 6144). Dengan K kelipatan 64, setiap baris
# A dan qweight juga sejajar 64 byte (varian AVX512 butuh baris qweight sejajar 16 byte).
FAST_K_MULTIPLE = 64
ALIGN_BYTES = 64
# Kapabilitas ATen x86 (torch.backends.cpu.get_cpu_capability) tempat kernel bf16 tervektorisasi. DEFAULT memakai
# versi skalar. Di aarch64 versi NEON dipakai untuk semua kapabilitas (DEFAULT / SVE256), jadi tidak dibatasi.
VECTOR_CAPABILITIES = ("AVX2", "AVX512")
_X86_MACHINES = ("x86_64", "amd64", "x64", "i386", "i686")
_ARM64_MACHINES = ("aarch64", "arm64")
# Jumlah elemen bobot per blok saat kuantisasi (fp32 sementara ~16 MB per blok).
_BLOCK_ELEMS = 1 << 22
# Uji kernel di proses terpisah (``python int8_quant.py --selftest``): (N, K) bobot LM VoxCPM2 (q/o_proj 2048x2048,
# k/v_proj 256x2048, gate/up_proj 6144x2048, down_proj 2048x6144) dan jumlah baris M (decode 1, blok sisa 7,
# prefill 300). Baris keluaran diawali SELFTEST_MARKER lalu JSON.
SELFTEST_SHAPES = ((2048, 2048), (256, 2048), (6144, 2048), (2048, 6144))
SELFTEST_ROWS = (1, 7, 300)
SELFTEST_MARKER = "INT8_SELFTEST"

_FAST_KERNEL: dict[str, bool] = {}


def _kernel_op() -> Any:
    try:
        return torch.ops.aten._weight_int8pack_mm
    except (AttributeError, RuntimeError):
        return None


_INT8_MM: Any = _kernel_op()  # op yang dipanggil forward (variabel modul agar bisa diamati di pengujian)


def _cpu_capability() -> str | None:
    """Kapabilitas CPU yang dipilih ATen (mis. AVX2, AVX512, DEFAULT); None bila torch tidak menyediakannya."""
    try:
        return str(torch.backends.cpu.get_cpu_capability()).upper()
    except Exception:  # noqa: BLE001 - torch lama: tidak diketahui
        return None


def _machine() -> str:
    return platform.machine().lower()


def _kernel_vectorized() -> tuple[bool, str]:
    """(kernel bf16 tervektorisasi di CPU ini?, keterangan untuk log)."""
    machine = _machine()
    capability = _cpu_capability()
    where = f"{machine or '?'}, kapabilitas {capability or '?'}"
    if machine in _ARM64_MACHINES:
        return True, where
    if machine in _X86_MACHINES:
        # Kapabilitas tidak diketahui (torch lama): tetap dicoba, uji kebenaran tetap berlaku.
        return capability is None or capability in VECTOR_CAPABILITIES, where
    return False, where  # ppc64le / s390x / lainnya: versi skalar


def fast_kernel_available() -> bool:
    """True bila ``aten::_weight_int8pack_mm`` ada, tervektorisasi di CPU ini, dan hasilnya benar (bf16 & fp32).

    x86 tanpa AVX2/AVX512 (kapabilitas DEFAULT) memakai versi skalar yang lebih lambat dari dequantisasi, jadi
    jalur cepat tidak dipakai (dicatat sekali di log). Selain itu diuji sekali dengan bentuk yang aman (K=128,
    buffer baru yang sejajar). Hasilnya disimpan di cache.
    """
    cached = _FAST_KERNEL.get("ok")
    if cached is not None:
        return cached
    ok = False
    op = _kernel_op()
    vectorized, where = _kernel_vectorized()
    if op is None:
        logger.info("Kernel _weight_int8pack_mm tidak ada di torch ini; memakai dequantisasi.")
    elif not vectorized:
        logger.info(
            "Kernel int8 di CPU ini (%s) tidak tervektorisasi (lebih lambat dari dequantisasi); memakai dequantisasi.",
            where,
        )
    else:
        try:
            ok = _self_test(op)
        except Exception as exc:  # noqa: BLE001 - kernel tidak bisa dipakai: jalur dequantisasi
            logger.info("Kernel _weight_int8pack_mm tidak bisa dipakai (%s: %s).", type(exc).__name__, exc)
            ok = False
    _FAST_KERNEL["ok"] = ok
    return ok


@torch.no_grad()
def _self_test(op: Any) -> bool:
    generator = torch.Generator().manual_seed(1234)
    weight = torch.randn(8, 128, generator=generator)
    qweight, scales = quantize_weight(weight)
    reference_weight = qweight.to(torch.float32) * scales.to(torch.float32)[:, None]
    for dtype in FAST_DTYPES:
        x = torch.randn(3, 128, generator=generator).to(dtype)
        out = op(x.contiguous(), qweight, scales.to(dtype))
        expected = x.to(torch.float32) @ reference_weight.T
        if out.shape != expected.shape or out.dtype != dtype:
            return False
        error = (out.to(torch.float32) - expected).norm() / expected.norm().clamp_min(1e-12)
        if not math.isfinite(float(error)) or float(error) > 2e-2:
            return False
    return True


@torch.no_grad()
def quantize_weight(weight: torch.Tensor, *, block_elems: int = _BLOCK_ELEMS) -> tuple[torch.Tensor, torch.Tensor]:
    """Kuantisasi simetris per baris (kanal output): return ``(qweight int8 [N, K], scales [N])``.

    ``scales`` memakai dtype bobot asli dan sudah dibulatkan ke dtype itu SEBELUM ``qweight`` dihitung, sehingga
    ``qweight * scales`` adalah pendekatan terbaik untuk skala yang benar-benar disimpan. Dihitung per blok baris
    dalam float32 (memori sementara kecil). Baris nol (atau skala yang underflow) mendapat skala 1 dan qweight 0.
    """
    if weight.dim() != 2 or not weight.is_floating_point():
        raise ValueError(f"Bobot harus tensor float 2-D, bukan {tuple(weight.shape)} {weight.dtype}.")
    rows, cols = weight.shape
    scale_dtype = weight.dtype
    qweight = torch.empty((rows, cols), dtype=torch.int8, device=weight.device)
    scales = torch.empty(rows, dtype=scale_dtype, device=weight.device)
    step = max(1, int(block_elems) // max(1, cols))
    for start in range(0, rows, step):
        stop = min(rows, start + step)
        block = weight[start:stop].to(torch.float32)
        if not bool(torch.isfinite(block).all()):
            raise ValueError("Bobot berisi NaN/inf; kuantisasi dibatalkan.")
        scale = (block.abs().amax(dim=1) / 127.0).to(scale_dtype)
        scale = torch.where(scale > 0, scale, torch.ones_like(scale))
        quantized = torch.round(block / scale.to(torch.float32)[:, None]).clamp_(-127, 127)
        qweight[start:stop] = quantized.to(torch.int8)
        scales[start:stop] = scale
    return qweight, scales


def _aligned(tensor: torch.Tensor) -> bool:
    return tensor.is_contiguous() and tensor.data_ptr() % ALIGN_BYTES == 0


class Int8WeightOnlyLinear(nn.Module):
    """Pengganti ``nn.Linear``: bobot int8 + skala per kanal output, aktivasi & bias tetap bf16/fp32.

    ``use_fast`` (atribut biasa) = boleh memakai kernel ``_weight_int8pack_mm``; otomatis False bila
    ``in_features`` bukan kelipatan ``FAST_K_MULTIPLE``. ``qweight`` selalu disimpan bersambung dan sejajar
    ``ALIGN_BYTES`` (view yang bergeser disalin ke buffer baru). Input N-D diratakan menjadi 2-D lalu dikembalikan.
    """

    def __init__(
        self,
        qweight: torch.Tensor,
        scales: torch.Tensor,
        bias: torch.Tensor | None = None,
        *,
        use_fast: bool = True,
    ) -> None:
        super().__init__()
        if qweight.dtype != torch.int8 or qweight.dim() != 2:
            raise ValueError("qweight harus tensor int8 2-D [out_features, in_features].")
        out_features, in_features = qweight.shape
        if scales.dim() != 1 or scales.shape[0] != out_features:
            raise ValueError("scales harus 1-D dengan panjang out_features.")
        if bias is not None and (bias.dim() != 1 or bias.shape[0] != out_features):
            raise ValueError("bias harus 1-D dengan panjang out_features.")
        self.in_features = int(in_features)
        self.out_features = int(out_features)
        qweight = qweight.contiguous()
        if not _aligned(qweight):
            # Varian AVX512 membaca baris qweight dengan load sejajar 16 byte: salin ke buffer baru (c10 selalu
            # sejajar 64 byte).
            qweight = qweight.clone(memory_format=torch.contiguous_format)
        self.register_buffer("qweight", qweight)
        self.register_buffer("scales", scales.contiguous())
        self.register_buffer("bias", bias)
        self.use_fast = bool(use_fast) and self.in_features % FAST_K_MULTIPLE == 0 and fast_kernel_available()

    @classmethod
    def from_linear(cls, linear: nn.Linear, *, use_fast: bool = True) -> Int8WeightOnlyLinear:
        """Buat dari ``nn.Linear`` (bias dipakai bersama, tidak disalin)."""
        weight = linear.weight.detach()
        qweight, scales = quantize_weight(weight)
        bias = linear.bias.detach() if linear.bias is not None else None
        return cls(qweight, scales, bias, use_fast=use_fast)

    @property
    def weight_bytes(self) -> int:
        qweight_bytes = self.qweight.numel() * self.qweight.element_size()
        return int(qweight_bytes + self.scales.numel() * self.scales.element_size())

    def extra_repr(self) -> str:
        return (
            f"in_features={self.in_features}, out_features={self.out_features}, bias={self.bias is not None}, "
            f"scales={str(self.scales.dtype).replace('torch.', '')}, fast={self.use_fast}"
        )

    def _fast_ok(self, x2d: torch.Tensor) -> bool:
        if not self.use_fast or x2d.dtype not in FAST_DTYPES or x2d.device.type != "cpu":
            return False
        rows = int(x2d.shape[0])
        limit = FAST_MAX_ROWS.get(x2d.dtype)
        return rows > 0 and (limit is None or rows <= limit)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        lead = x.shape[:-1]
        x2d = x.reshape(-1, self.in_features)
        out: torch.Tensor | None = None
        if self._fast_ok(x2d):
            if not _aligned(x2d):
                x2d = x2d.clone(memory_format=torch.contiguous_format)
            # qweight juga dicek di sini: buffer bisa diganti setelah __init__ (mis. load_state_dict(assign=True)).
            if _aligned(x2d) and _aligned(self.qweight):
                scales = self.scales if self.scales.dtype == x2d.dtype else self.scales.to(x2d.dtype)
                out = _INT8_MM(x2d, self.qweight, scales)
        if out is None:
            out = F.linear(x2d, self.qweight.to(x2d.dtype)) * self.scales.to(x2d.dtype)
        if self.bias is not None:
            out = out + self.bias.to(out.dtype)
        return out.reshape(*lead, self.out_features)


@dataclass
class QuantStats:
    """Ringkasan kuantisasi (untuk log dan ``engine.info()``)."""

    scope: str
    fast_kernel: bool = False
    layers: int = 0
    fast_layers: int = 0
    params: int = 0
    bytes_before: int = 0
    bytes_after: int = 0
    seconds: float = 0.0
    modules: list[str] = field(default_factory=list)
    missing: list[str] = field(default_factory=list)

    @property
    def bytes_saved(self) -> int:
        return max(0, self.bytes_before - self.bytes_after)

    @property
    def matmul(self) -> str:
        """'fast' (semua layer memakai kernel int8), 'fallback' (tidak ada), atau 'mixed'."""
        if self.layers and self.fast_layers == self.layers:
            return "fast"
        return "mixed" if self.fast_layers else "fallback"

    def to_dict(self) -> dict[str, Any]:
        return {
            "scope": self.scope,
            "layers": self.layers,
            "fast_layers": self.fast_layers,
            "matmul": self.matmul,
            "params": self.params,
            "bytes_before": self.bytes_before,
            "bytes_after": self.bytes_after,
            "bytes_saved": self.bytes_saved,
            "seconds": round(self.seconds, 2),
            "modules": list(self.modules),
            "missing": list(self.missing),
        }


def _linear_slots(root: nn.Module) -> list[tuple[nn.Module, str, nn.Linear]]:
    """Semua slot ``(induk, nama, linear)`` di bawah ``root`` yang berisi ``nn.Linear`` (tipe persis).

    Memakai ``induk._modules`` (bukan ``named_children()``, yang melewati modul yang sama di bawah nama kedua), jadi
    Linear yang dipasang di dua nama (weight tying, ``ModuleList([lin, lin])``) muncul di setiap slotnya.
    """
    return [
        (parent, name, child)
        for parent in root.modules()
        for name, child in parent._modules.items()
        if child is not None and type(child) is nn.Linear
    ]


@torch.no_grad()
def quantize_linear_layers(
    root: nn.Module,
    *,
    use_fast: bool = True,
    stats: QuantStats | None = None,
    model: nn.Module | None = None,
) -> QuantStats:
    """Ganti setiap ``nn.Linear`` (tipe persis, bukan subclass) di bawah ``root`` dengan ``Int8WeightOnlyLinear``.

    Setiap slot diganti, juga Linear yang sama di bawah dua nama atau dua induk (weight tying): bobotnya
    dikuantisasi sekali dan semua slotnya menunjuk modul int8 yang sama. ``model`` (mis. model lengkap): slot DI
    LUAR ``root`` yang berisi Linear yang sama ikut diganti, jadi tidak ada submodul yang tertinggal menunjuk modul
    lama. Layer diganti satu per satu dan bobot aslinya langsung dilepas (parameter modul lama dikosongkan), jadi
    pemakaian memori turun bertahap. Referensi yang bukan slot modul (mis. variabel Python) tetap menunjuk modul lama
    yang sudah tanpa bobot. ``root`` sendiri tidak diganti walau berupa ``nn.Linear``.
    """
    stats = stats if stats is not None else QuantStats(scope="custom", fast_kernel=use_fast)
    targets = _linear_slots(root)  # dikumpulkan semua sebelum ada slot yang diganti
    # id(modul lama) -> (modul lama, pengganti int8). Modul lama ikut disimpan agar id-nya tidak dipakai objek lain
    # sebelum slot di luar root dicek; parameternya sudah dikosongkan, jadi kecil.
    done: dict[int, tuple[nn.Linear, Int8WeightOnlyLinear]] = {}
    for parent, child_name, linear in targets:
        entry = done.get(id(linear))
        if entry is None:
            weight = linear.weight
            quantized = Int8WeightOnlyLinear.from_linear(linear, use_fast=use_fast)
            stats.layers += 1
            stats.fast_layers += int(quantized.use_fast)
            stats.params += int(weight.numel())
            stats.bytes_before += int(weight.numel() * weight.element_size())
            stats.bytes_after += quantized.weight_bytes
            entry = done[id(linear)] = (linear, quantized)
            # Lepas bobot lama sekarang juga (RAM turun per layer). Slot lain yang masih menunjuk modul lama diganti
            # di loop ini (di bawah root) atau di bawah (di luar root, bila ``model`` diberikan).
            linear._parameters.clear()
            del weight, quantized
        setattr(parent, child_name, entry[1])
    if model is not None and done:
        for parent, child_name, linear in _linear_slots(model):
            entry = done.get(id(linear))
            if entry is not None and entry[0] is linear:
                setattr(parent, child_name, entry[1])
    return stats


def quantize_model(
    model: nn.Module,
    scope: str = "lm",
    *,
    fast: bool | None = None,
    release: Callable[[], None] | None = None,
) -> QuantStats:
    """Kuantisasi submodul ``SCOPES[scope]`` dari ``model`` (VoxCPM2Model) di tempat.

    ``fast``: None = pakai kernel int8 bila tersedia & lolos uji; False = selalu dequantisasi on-the-fly.
    ``release`` (mis. gc + malloc_trim) dipanggil setelah setiap submodul. Submodul yang tidak ada dicatat di
    ``stats.missing`` (tidak error). Linear yang juga dipasang di luar scope (atau di dua submodul scope) ikut
    menunjuk modul int8 yang sama dan dihitung sekali.
    """
    if scope not in SCOPES:
        raise ValueError(f"Scope kuantisasi tidak dikenal: {scope!r} (pakai {' atau '.join(SCOPES)}).")
    use_fast = fast_kernel_available() if fast is None or fast else False
    stats = QuantStats(scope=scope, fast_kernel=use_fast)
    started = time.perf_counter()
    for name in SCOPES[scope]:
        submodule = getattr(model, name, None)
        if not isinstance(submodule, nn.Module):
            stats.missing.append(name)
            continue
        quantize_linear_layers(submodule, use_fast=use_fast, stats=stats, model=model)
        stats.modules.append(name)
        if release is not None:
            release()
    stats.seconds = time.perf_counter() - started
    return stats


# ---------------------------------------------------------------------------
# Uji kernel di proses terpisah (dipanggil tts_engine sebelum model dimuat)
# ---------------------------------------------------------------------------


def _selftest_input(rows: int, cols: int, dtype: torch.dtype, layout: str, generator: torch.Generator) -> torch.Tensor:
    if layout == "misaligned":
        big = torch.randn(rows * cols + 1, generator=generator).to(dtype)
        return big[1:].view(rows, cols)  # alamat bergeser satu elemen: guard harus menyalinnya
    if layout == "noncontiguous":
        return torch.randn(cols, rows, generator=generator).to(dtype).T
    return torch.randn(rows, cols, generator=generator).to(dtype)


@torch.no_grad()
def kernel_selftest() -> dict[str, Any]:
    """Uji kernel int8 lewat ``Int8WeightOnlyLinear`` sungguhan dengan bentuk produksi; return ringkasan (JSON-safe).

    Untuk setiap (N, K) di ``SELFTEST_SHAPES``: bf16 dengan M di ``SELFTEST_ROWS``, fp32 dengan M=1, plus input bf16
    yang alamatnya bergeser dan yang tidak bersambung (disalin guard), dibandingkan dengan referensi dequantisasi
    float32. Dijalankan di PROSES TERPISAH (``python int8_quant.py --selftest``): bila kernel crash di CPU ini, hanya
    proses uji yang mati. ``fast`` False = jalur cepat memang tidak dipakai di CPU/torch ini (tidak ada yang diuji).
    """
    started = time.perf_counter()
    result: dict[str, Any] = {
        "ok": False, "fast": False, "calls": 0, "problems": [], "capability": _cpu_capability(),
        "torch": str(torch.__version__),
    }
    if not fast_kernel_available():
        vectorized, where = _kernel_vectorized()
        reason = "kernel int8 tidak tersedia atau gagal uji kecil" if vectorized else f"tidak tervektorisasi ({where})"
        result.update(ok=True, reason=f"jalur cepat tidak dipakai: {reason}")
        return result
    global _INT8_MM
    real = _INT8_MM
    calls = 0

    def counting(*args: Any) -> Any:
        nonlocal calls
        calls += 1
        return real(*args)

    problems: list[str] = []
    expected_calls = 0
    generator = torch.Generator().manual_seed(4321)
    _INT8_MM = counting
    try:
        for n, k in SELFTEST_SHAPES:
            qweight = torch.randint(-127, 128, (n, k), dtype=torch.int8, generator=generator)
            scales = (torch.rand(n, generator=generator) * 0.02 + 0.001).to(torch.bfloat16)
            layer = Int8WeightOnlyLinear(qweight, scales, use_fast=True)
            reference = qweight.to(torch.float32) * scales.to(torch.float32)[:, None]
            cases = [(torch.bfloat16, rows, "aligned") for rows in SELFTEST_ROWS]
            cases += [(torch.float32, 1, "aligned"), (torch.bfloat16, 7, "misaligned"),
                      (torch.bfloat16, 7, "noncontiguous")]
            for dtype, rows, layout in cases:
                x = _selftest_input(rows, k, dtype, layout, generator)
                out = layer(x)
                expected_calls += 1
                expected = x.to(torch.float32) @ reference.T
                label = f"N={n} K={k} M={rows} {str(dtype).replace('torch.', '')} {layout}"
                if tuple(out.shape) != (rows, n) or out.dtype != dtype:
                    problems.append(f"{label}: bentuk/dtype {tuple(out.shape)} {out.dtype}")
                    continue
                error = float((out.to(torch.float32) - expected).norm() / expected.norm().clamp_min(1e-12))
                if not math.isfinite(error) or error > 2e-2:
                    problems.append(f"{label}: galat relatif {error:.4g}")
    finally:
        _INT8_MM = real
    if calls != expected_calls:
        problems.append(f"kernel dipanggil {calls}x, seharusnya {expected_calls}x")
    result.update(ok=not problems, fast=True, calls=calls, problems=problems,
                  seconds=round(time.perf_counter() - started, 2))
    return result


def _selftest_main(argv: list[str] | None = None) -> int:
    """``python int8_quant.py --selftest``: cetak satu baris ``INT8_SELFTEST {json}``; exit 0 = lulus, 1 = gagal."""
    args = sys.argv[1:] if argv is None else list(argv)
    if args != ["--selftest"]:
        print("Pemakaian: python int8_quant.py --selftest", file=sys.stderr)
        return 2
    try:
        result = kernel_selftest()
    except Exception as exc:  # noqa: BLE001 - error biasa (bukan crash): dilaporkan sebagai gagal
        result = {"ok": False, "fast": True, "problems": [f"{type(exc).__name__}: {exc}"]}
    print(f"{SELFTEST_MARKER} {json.dumps(result, ensure_ascii=True)}", flush=True)
    return 0 if result.get("ok") else 1


if __name__ == "__main__":
    sys.exit(_selftest_main())
