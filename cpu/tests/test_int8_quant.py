"""Uji kuantisasi int8 weight-only (int8_quant.py) untuk mode hemat RAM (LOW_MEMORY=1).

Butuh torch. Di lingkungan uji biasa torch tidak terpasang, sehingga semua test di modul ini di-skip. Untuk menguji
sungguhan, jalankan dengan torch CPU terpasang (mis. venv server: .venv/bin/python -m unittest tests.test_int8_quant).
Model kecil buatan sendiri meniru struktur VoxCPM2 (base_lm, residual_lm, feat_encoder, feat_decoder, stop_proj).
"""

from __future__ import annotations

import contextlib
import copy
import gc
import io
import json
import logging
import os
import shutil
import subprocess
import sys
import tempfile
import types
import unittest
import weakref
from pathlib import Path
from unittest import mock

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

try:
    import torch
    import torch.nn.functional as F
    from torch import nn

    HAVE_TORCH = True
except ImportError:  # pragma: no cover - lingkungan uji biasa
    HAVE_TORCH = False

if HAVE_TORCH:
    import int8_quant as iq

LM_LINEARS = 12  # base_lm 2 lapis x 4 + residual_lm 1 lapis x 4
ALL_LINEARS = 22  # + feat_encoder (in_proj + 4) + feat_decoder (out_proj + 4)


def cosine(a, b) -> float:
    return F.cosine_similarity(a.float().flatten(), b.float().flatten(), dim=0).item()


def make_block(hidden: int, ffn: int, layers: int):
    """Mirip lapisan MiniCPM: proyeksi attention + MLP di dalam ModuleList bersarang (semua tanpa bias)."""
    return nn.ModuleDict({
        "layers": nn.ModuleList([
            nn.ModuleDict({
                "q_proj": nn.Linear(hidden, hidden, bias=False),
                "k_proj": nn.Linear(hidden, hidden // 4, bias=False),
                "gate_proj": nn.Linear(hidden, ffn, bias=False),
                "down_proj": nn.Linear(ffn, hidden, bias=False),
            })
            for _ in range(layers)
        ])
    })


def make_model(dtype, *, with_residual: bool = True):
    """Model mini berstruktur VoxCPM2; feat_encoder.in_proj punya K=40 (bukan kelipatan 64 -> jalur dequantisasi)."""
    torch.manual_seed(0)
    model = nn.Module()
    model.base_lm = make_block(128, 256, 2)
    if with_residual:
        model.residual_lm = make_block(128, 256, 1)
    model.feat_encoder = nn.ModuleDict({"in_proj": nn.Linear(40, 128, bias=True), "encoder": make_block(128, 256, 1)})
    model.feat_decoder = nn.ModuleDict({"out_proj": nn.Linear(128, 64, bias=True), "decoder": make_block(128, 256, 1)})
    model.stop_proj = nn.Linear(128, 128)
    return model.to(dtype).eval()


def linears(module):
    return {name: child for name, child in module.named_modules() if type(child) is nn.Linear}


def quantized(module):
    return {name: child for name, child in module.named_modules() if isinstance(child, iq.Int8WeightOnlyLinear)}


@contextlib.contextmanager
def cpu_capability(name, machine="x86_64"):
    """Kapabilitas CPU palsu untuk ``fast_kernel_available`` (cache hasil uji dikosongkan sebelum dan sesudahnya)."""
    iq._FAST_KERNEL.clear()
    try:
        with mock.patch.object(iq, "_cpu_capability", return_value=name), \
                mock.patch.object(iq, "_machine", return_value=machine):
            yield
    finally:
        iq._FAST_KERNEL.clear()


class VectorCpuMixin:
    """Uji yang butuh jalur cepat: CPU dianggap AVX2 (kernel tervektorisasi), apa pun kapabilitas mesin uji."""

    def setUp(self):
        super().setUp()
        patcher = cpu_capability("AVX2")
        patcher.__enter__()
        self.addCleanup(patcher.__exit__, None, None, None)


@unittest.skipUnless(HAVE_TORCH, "torch tidak terpasang (uji int8 hanya jalan dengan torch CPU)")
class QuantizeWeightTest(unittest.TestCase):
    def test_roundtrip_dtype_and_scales(self):
        torch.manual_seed(1)
        for dtype in (torch.bfloat16, torch.float32):
            with self.subTest(dtype=dtype):
                weight = torch.randn(64, 256).to(dtype)
                qweight, scales = iq.quantize_weight(weight)
                self.assertEqual((qweight.dtype, tuple(qweight.shape)), (torch.int8, (64, 256)))
                self.assertEqual((scales.dtype, tuple(scales.shape)), (dtype, (64,)))
                self.assertLessEqual(int(qweight.abs().max()), 127)
                self.assertGreaterEqual(int(qweight.abs().amax(dim=1).min()), 126, "baris memakai rentang penuh")
                restored = qweight.float() * scales.float()[:, None]
                self.assertGreater(cosine(restored, weight), 0.9999)
                relative = ((restored - weight.float()).norm() / weight.float().norm()).item()
                self.assertLess(relative, 0.01)
                # Galat per elemen maksimal setengah langkah skala (+ sedikit karena skala disimpan di dtype bobot).
                step = scales.float()[:, None]
                self.assertTrue(bool(((restored - weight.float()).abs() <= step * 0.51 + 1e-6).all()))

    def test_zero_rows_blocks_and_invalid_input(self):
        weight = torch.randn(10, 64)
        weight[3] = 0.0
        qweight, scales = iq.quantize_weight(weight)
        self.assertEqual(float(scales[3]), 1.0)
        self.assertEqual(int(qweight[3].abs().sum()), 0)
        small_q, small_s = iq.quantize_weight(weight, block_elems=100)  # 1 baris per blok
        self.assertTrue(torch.equal(small_q, qweight))
        self.assertTrue(torch.equal(small_s, scales))
        bad = weight.clone()
        bad[0, 0] = float("nan")
        with self.assertRaises(ValueError):
            iq.quantize_weight(bad)
        with self.assertRaises(ValueError):
            iq.quantize_weight(torch.randn(4, 4, 4))
        with self.assertRaises(ValueError):
            iq.quantize_weight(torch.ones(4, 4, dtype=torch.int32))


@unittest.skipUnless(HAVE_TORCH, "torch tidak terpasang (uji int8 hanya jalan dengan torch CPU)")
class Int8LinearTest(VectorCpuMixin, unittest.TestCase):
    def test_matches_nn_linear_bf16_fp32_2d_3d_bias(self):
        torch.manual_seed(2)
        for dtype in (torch.bfloat16, torch.float32):
            for bias in (False, True):
                linear = nn.Linear(256, 192, bias=bias).to(dtype)
                layer = iq.Int8WeightOnlyLinear.from_linear(linear)
                self.assertIsInstance(layer, nn.Module)
                self.assertEqual((layer.in_features, layer.out_features), (256, 192))
                for shape in ((5, 256), (2, 3, 256), (1, 256)):
                    with self.subTest(dtype=dtype, bias=bias, shape=shape):
                        x = torch.randn(*shape).to(dtype)
                        with torch.inference_mode():
                            expected = linear(x)
                            got = layer(x)
                        self.assertEqual(got.shape, expected.shape)
                        self.assertEqual(got.dtype, dtype)
                        self.assertGreaterEqual(cosine(got, expected), 0.999)
                        # Referensi persis: bobot dequantisasi dalam float32.
                        dequant = layer.qweight.float() * layer.scales.float()[:, None]
                        exact = x.float() @ dequant.T + (linear.bias.float() if bias else 0.0)
                        self.assertGreaterEqual(cosine(got, exact), 0.9999)

    def test_fast_kernel_and_fallback_agree(self):
        if not iq.fast_kernel_available():
            self.skipTest("kernel _weight_int8pack_mm tidak tersedia di torch ini")
        torch.manual_seed(3)
        calls = []
        real = iq._INT8_MM

        def spy(*args):
            calls.append(tuple(args[0].shape))
            return real(*args)

        for dtype, rows in ((torch.bfloat16, (1, 3, 17)), (torch.float32, (1,))):
            linear = nn.Linear(256, 320, bias=True).to(dtype)
            layer = iq.Int8WeightOnlyLinear.from_linear(linear)
            self.assertTrue(layer.use_fast)
            for count in rows:
                with self.subTest(dtype=dtype, rows=count):
                    x = torch.randn(count, 256).to(dtype)
                    calls.clear()
                    with mock.patch.object(iq, "_INT8_MM", spy), torch.inference_mode():
                        layer.use_fast = True
                        fast = layer(x)
                        layer.use_fast = False
                        slow = layer(x)
                    self.assertEqual(calls, [(count, 256)], "jalur cepat memanggil kernel int8 tepat sekali")
                    self.assertGreaterEqual(cosine(fast, slow), 0.99999)
                    relative = ((fast.float() - slow.float()).norm() / slow.float().norm()).item()
                    self.assertLess(relative, 1e-2)

    def test_fast_path_rules_per_dtype(self):
        if not iq.fast_kernel_available():
            self.skipTest("kernel _weight_int8pack_mm tidak tersedia di torch ini")
        bf16 = iq.Int8WeightOnlyLinear.from_linear(nn.Linear(128, 64).to(torch.bfloat16))
        fp32 = iq.Int8WeightOnlyLinear.from_linear(nn.Linear(128, 64))
        self.assertTrue(bf16._fast_ok(torch.zeros(300, 128, dtype=torch.bfloat16)))
        self.assertTrue(fp32._fast_ok(torch.zeros(1, 128)))
        self.assertFalse(fp32._fast_ok(torch.zeros(2, 128)), "kernel fp32 skalar: hanya 1 baris")
        self.assertFalse(bf16._fast_ok(torch.zeros(0, 128, dtype=torch.bfloat16)))
        self.assertFalse(bf16._fast_ok(torch.zeros(2, 128, dtype=torch.float16)))
        bf16.use_fast = False
        self.assertFalse(bf16._fast_ok(torch.zeros(2, 128, dtype=torch.bfloat16)))
        disabled = iq.Int8WeightOnlyLinear.from_linear(nn.Linear(128, 64).to(torch.bfloat16), use_fast=False)
        self.assertFalse(disabled.use_fast)

    def test_misaligned_and_noncontiguous_inputs_are_safe(self):
        # Kernel bf16 crash (segfault) bila alamat aktivasi tidak sejajar: modul harus menyalinnya dulu.
        torch.manual_seed(4)
        linear = nn.Linear(256, 128, bias=False).to(torch.bfloat16)
        layer = iq.Int8WeightOnlyLinear.from_linear(linear)
        big = torch.randn(1 + 4 * 256).to(torch.bfloat16)
        misaligned = big[1:].view(4, 256)
        self.assertNotEqual(misaligned.data_ptr() % iq.ALIGN_BYTES, 0)
        transposed = torch.randn(256, 4).to(torch.bfloat16).T
        self.assertFalse(transposed.is_contiguous())
        with torch.inference_mode():
            for x in (misaligned, transposed):
                got = layer(x)
                self.assertTrue(torch.equal(got, layer(x.clone(memory_format=torch.contiguous_format))))
                self.assertGreaterEqual(cosine(got, linear(x)), 0.999)

    def test_misaligned_qweight_view_is_copied_to_aligned_buffer(self):
        # Varian AVX512 kernel membaca baris qweight dengan load sejajar 16 byte: qweight selalu disimpan sejajar.
        torch.manual_seed(7)
        n, k = 64, 256
        big = torch.randint(-127, 128, (n * k + 1,), dtype=torch.int8)
        view = big[1:].view(n, k)
        self.assertNotEqual(view.data_ptr() % iq.ALIGN_BYTES, 0)
        scales = (torch.rand(n) * 0.02 + 0.001).to(torch.bfloat16)
        layer = iq.Int8WeightOnlyLinear(view, scales)
        self.assertEqual(layer.qweight.data_ptr() % iq.ALIGN_BYTES, 0)
        self.assertTrue(layer.qweight.is_contiguous())
        self.assertTrue(torch.equal(layer.qweight, view))
        reference = iq.Int8WeightOnlyLinear(view.clone(), scales)
        x = torch.randn(5, k).to(torch.bfloat16)
        with torch.inference_mode():
            self.assertTrue(torch.equal(layer(x), reference(x)))
        aligned = view.clone()
        self.assertIs(iq.Int8WeightOnlyLinear(aligned, scales).qweight, aligned, "qweight sejajar tidak disalin")

    def test_kernel_never_gets_misaligned_qweight(self):
        # Buffer yang diganti setelah __init__ (mis. load_state_dict(assign=True)) dicek lagi saat forward.
        if not iq.fast_kernel_available():
            self.skipTest("kernel _weight_int8pack_mm tidak tersedia di torch ini")
        torch.manual_seed(8)
        linear = nn.Linear(256, 64, bias=False).to(torch.bfloat16)
        layer = iq.Int8WeightOnlyLinear.from_linear(linear)
        self.assertTrue(layer.use_fast)
        big = torch.empty(64 * 256 + 1, dtype=torch.int8)
        layer.qweight = big[1:].view(64, 256).copy_(layer.qweight)
        self.assertNotEqual(layer.qweight.data_ptr() % iq.ALIGN_BYTES, 0)
        x = torch.randn(3, 256).to(torch.bfloat16)
        with torch.inference_mode(), mock.patch.object(iq, "_INT8_MM", side_effect=AssertionError("dipanggil")):
            got = layer(x)
        dequant = layer.qweight.float() * layer.scales.float()[:, None]
        self.assertGreaterEqual(cosine(got, x.float() @ dequant.T), 0.9999)

    def test_unsafe_in_features_use_fallback(self):
        # K=40 dan K=100: kernel bf16 crash atau salah tanpa error (diukur) -> selalu jalur dequantisasi.
        torch.manual_seed(5)
        for in_features in (40, 100):
            with self.subTest(in_features=in_features):
                linear = nn.Linear(in_features, 64).to(torch.bfloat16)
                layer = iq.Int8WeightOnlyLinear.from_linear(linear)
                self.assertFalse(layer.use_fast)
                x = torch.randn(3, in_features).to(torch.bfloat16)
                with torch.inference_mode(), mock.patch.object(iq, "_INT8_MM", side_effect=AssertionError("dipanggil")):
                    got = layer(x)
                self.assertGreaterEqual(cosine(got, linear(x)), 0.999)

    def test_buffers_state_dict_repr_and_grad(self):
        linear = nn.Linear(128, 32).to(torch.bfloat16)
        layer = iq.Int8WeightOnlyLinear.from_linear(linear)
        state = layer.state_dict()
        self.assertEqual(set(state), {"qweight", "scales", "bias"})
        self.assertEqual(state["qweight"].dtype, torch.int8)
        self.assertEqual(state["bias"].dtype, torch.bfloat16)
        self.assertEqual(list(layer.parameters()), [])
        self.assertIn("fast=", repr(layer))
        self.assertEqual(layer.weight_bytes, 128 * 32 + 32 * 2)
        out = layer(torch.randn(2, 128).to(torch.bfloat16))
        self.assertFalse(out.requires_grad)
        no_bias = iq.Int8WeightOnlyLinear.from_linear(nn.Linear(128, 32, bias=False))
        self.assertIsNone(no_bias.bias)
        with self.assertRaises(ValueError):
            iq.Int8WeightOnlyLinear(torch.zeros(4, 4), torch.ones(4))
        with self.assertRaises(ValueError):
            iq.Int8WeightOnlyLinear(torch.zeros(4, 4, dtype=torch.int8), torch.ones(3))


@unittest.skipUnless(HAVE_TORCH, "torch tidak terpasang (uji int8 hanya jalan dengan torch CPU)")
class QuantizeModelTest(VectorCpuMixin, unittest.TestCase):
    def assert_close_to_reference(self, model, reference, dtype):
        torch.manual_seed(6)
        ref_linears = linears(reference)
        for name, layer in quantized(model).items():
            x = torch.randn(3, layer.in_features).to(dtype)
            with torch.inference_mode():
                self.assertGreaterEqual(cosine(layer(x), ref_linears[name](x)), 0.999, name)

    def test_scope_lm_only_touches_base_and_residual(self):
        for dtype in (torch.bfloat16, torch.float32):
            with self.subTest(dtype=dtype):
                model = make_model(dtype)
                reference = copy.deepcopy(model)
                before = {name: m.weight.numel() * m.weight.element_size() for name, m in linears(model).items()
                          if name.startswith(("base_lm.", "residual_lm."))}
                released = []
                stats = iq.quantize_model(model, "lm", release=lambda: released.append(1))
                self.assertEqual(stats.layers, LM_LINEARS)
                self.assertEqual(stats.modules, ["base_lm", "residual_lm"])
                self.assertEqual(stats.missing, [])
                self.assertEqual(len(released), 2, "release dipanggil setelah setiap submodul")
                self.assertEqual(set(quantized(model)), set(before))
                remaining = set(linears(model))
                self.assertIn("stop_proj", remaining)
                self.assertIn("feat_encoder.in_proj", remaining)
                self.assertTrue(all(not name.startswith(("base_lm.", "residual_lm.")) for name in remaining))
                self.assertEqual(stats.bytes_before, sum(before.values()))
                self.assertEqual(stats.params, sum(before.values()) // (2 if dtype == torch.bfloat16 else 4))
                self.assertEqual(stats.bytes_saved, stats.bytes_before - stats.bytes_after)
                ratio = stats.bytes_after / stats.bytes_before
                if dtype == torch.bfloat16:
                    self.assertTrue(0.49 < ratio < 0.53, ratio)  # int8 + skala ~= separuh bf16
                else:
                    self.assertTrue(0.24 < ratio < 0.28, ratio)
                info = stats.to_dict()
                self.assertEqual((info["scope"], info["layers"]), ("lm", LM_LINEARS))
                self.assertEqual(info["bytes_saved"], stats.bytes_saved)
                self.assertIn(info["matmul"], ("fast", "fallback"))
                self.assert_close_to_reference(model, reference, dtype)

    def test_scope_all_and_mixed_fast_layers(self):
        model = make_model(torch.bfloat16)
        reference = copy.deepcopy(model)
        stats = iq.quantize_model(model, "all")
        self.assertEqual(stats.layers, ALL_LINEARS)
        self.assertEqual(stats.modules, ["base_lm", "residual_lm", "feat_encoder", "feat_decoder"])
        self.assertEqual(set(linears(model)), {"stop_proj"}, "proyeksi di luar scope tidak disentuh")
        self.assertFalse(model.feat_encoder["in_proj"].use_fast, "K=40 -> dequantisasi")
        if iq.fast_kernel_available():
            self.assertEqual((stats.fast_layers, stats.matmul), (ALL_LINEARS - 1, "mixed"))
        self.assert_close_to_reference(model, reference, torch.bfloat16)

    def test_fast_disabled_missing_module_and_bad_scope(self):
        model = make_model(torch.bfloat16, with_residual=False)
        stats = iq.quantize_model(model, "lm", fast=False)
        self.assertEqual(stats.missing, ["residual_lm"])
        self.assertEqual(stats.layers, 8)
        self.assertEqual((stats.fast_layers, stats.matmul, stats.fast_kernel), (0, "fallback", False))
        self.assertTrue(all(not layer.use_fast for layer in quantized(model).values()))
        with self.assertRaises(ValueError):
            iq.quantize_model(make_model(torch.bfloat16), "semua")

    def test_original_weights_are_released(self):
        model = make_model(torch.bfloat16)
        in_scope = [m for name, m in linears(model).items() if name.startswith(("base_lm.", "residual_lm."))]
        refs = [weakref.ref(m.weight) for m in in_scope]
        del in_scope
        # Variabel Python (bukan slot modul) tidak bisa diganti: tetap menunjuk modul lama, tetapi bobotnya dilepas.
        holder = model.base_lm["layers"][0]["q_proj"]
        self.assertEqual(len(refs), LM_LINEARS)
        iq.quantize_model(model, "lm")
        gc.collect()
        self.assertEqual([ref() for ref in refs], [None] * LM_LINEARS)
        self.assertNotIn("weight", holder._parameters)

    def test_shared_linear_is_quantized_once(self):
        shared = nn.Linear(64, 64).to(torch.bfloat16)
        model = nn.Module()
        model.base_lm = nn.ModuleDict({"a": shared, "b": nn.Sequential(shared)})
        stats = iq.quantize_model(model, "lm")
        self.assertEqual(stats.layers, 1)
        self.assertIs(model.base_lm["a"], model.base_lm["b"][0])
        self.assertIsInstance(model.base_lm["a"], iq.Int8WeightOnlyLinear)

    def assert_aliases_work(self, layers, reference):
        """Semua nama menunjuk satu Int8WeightOnlyLinear yang sama, dan forward lewat setiap nama berjalan."""
        self.assertIsInstance(layers[0], iq.Int8WeightOnlyLinear)
        self.assertTrue(all(layer is layers[0] for layer in layers), [type(layer).__name__ for layer in layers])
        x = torch.randn(3, 128).to(torch.bfloat16)
        with torch.inference_mode():
            expected = reference(x)
            for layer in layers:
                self.assertGreaterEqual(cosine(layer(x), expected), 0.999)

    def test_linear_under_two_names_of_one_parent(self):
        # Weight tying klasik: self.a = self.b = lin (named_children() hanya melihat nama pertama).
        torch.manual_seed(9)
        lin = nn.Linear(128, 64).to(torch.bfloat16)
        reference = copy.deepcopy(lin)
        model = nn.Module()
        model.base_lm = nn.Module()
        model.base_lm.a = lin
        model.base_lm.b = lin
        stats = iq.quantize_model(model, "lm")
        self.assertEqual(stats.layers, 1)
        self.assert_aliases_work([model.base_lm.a, model.base_lm.b], reference)

    def test_repeated_linear_in_module_list_and_outside_scope(self):
        torch.manual_seed(10)
        lin = nn.Linear(128, 64).to(torch.bfloat16)
        reference = copy.deepcopy(lin)
        model = nn.Module()
        model.base_lm = nn.ModuleList([lin, lin])
        model.stop_proj = lin  # referensi di luar scope 'lm' ikut diganti, tidak tertinggal tanpa bobot
        stats = iq.quantize_model(model, "lm")
        self.assertEqual(stats.layers, 1)
        self.assert_aliases_work([model.base_lm[0], model.base_lm[1], model.stop_proj], reference)
        self.assertEqual(linears(model), {})

    def test_linear_shared_by_two_scope_submodules(self):
        torch.manual_seed(11)
        lin = nn.Linear(128, 64).to(torch.bfloat16)
        reference = copy.deepcopy(lin)
        model = nn.Module()
        model.base_lm = nn.Sequential(lin)
        model.residual_lm = nn.Sequential(nn.Linear(128, 128).to(torch.bfloat16), lin)
        stats = iq.quantize_model(model, "lm")
        self.assertEqual(stats.layers, 2, "Linear bersama dihitung sekali")
        self.assert_aliases_work([model.base_lm[0], model.residual_lm[1]], reference)

    def test_inference_mode_end_to_end(self):
        model = make_model(torch.bfloat16)
        reference = copy.deepcopy(model)
        iq.quantize_model(model, "lm")

        def run(net, x):
            for layer in net.base_lm["layers"]:
                h = layer["q_proj"](x)
                x = x + layer["down_proj"](F.silu(layer["gate_proj"](h)))
            return x

        x = torch.randn(2, 7, 128).to(torch.bfloat16)
        with torch.inference_mode():
            self.assertGreaterEqual(cosine(run(model, x), run(reference, x)), 0.999)


@unittest.skipUnless(HAVE_TORCH, "torch tidak terpasang (uji int8 hanya jalan dengan torch CPU)")
class VoxCPMEngineLowMemoryTorchTest(VectorCpuMixin, unittest.TestCase):
    """``VoxCPMEngine(low_memory=True)`` dengan torch sungguhan; modul voxcpm palsu memuat model mini.

    Uji kernel di proses terpisah (``python int8_quant.py --selftest``) ikut berjalan sungguhan sebelum model dimuat.
    """

    def test_engine_quantizes_loaded_model_and_generates(self):
        try:
            import numpy as np
            import soundfile as sf

            import tts_engine as te
        except ImportError:
            self.skipTest("numpy/soundfile tidak tersedia")
        sr = 48000
        tmp = Path(tempfile.mkdtemp(prefix="tts-int8-engine-"))
        self.addCleanup(shutil.rmtree, tmp, True)
        voices = tmp / "voices"
        voices.mkdir()
        t = np.arange(6 * sr) / sr
        sf.write(str(voices / "default.wav"), (0.2 * np.sin(2 * np.pi * 150 * t)).astype(np.float32), sr,
                 subtype="PCM_16")
        (voices / "default.txt").write_text("Halo, ini suara saya.\n", encoding="utf-8")
        model_dir = tmp / "model"
        model_dir.mkdir()
        (model_dir / "config.json").write_text(json.dumps({"dtype": "bfloat16", "architecture": "voxcpm2"}),
                                               encoding="utf-8")
        for name in ("model.safetensors", "audiovae.pth", "tokenizer.json"):
            (model_dir / name).write_text("x", encoding="utf-8")

        class TinyTTS(nn.Module):
            """Struktur seperti VoxCPM2Model: submodul LM, cache KV dari config.json, API prompt cache."""

            def __init__(self, path):
                super().__init__()
                config = json.loads((Path(path) / "config.json").read_text(encoding="utf-8"))
                self.config = types.SimpleNamespace(dtype=config["dtype"])
                tiny = make_model(torch.bfloat16)
                self.base_lm, self.residual_lm = tiny.base_lm, tiny.residual_lm
                self.feat_encoder, self.feat_decoder = tiny.feat_encoder, tiny.feat_decoder
                self.stop_proj = tiny.stop_proj
                length = int(config.get("max_length", 8192))
                for lm in (self.base_lm, self.residual_lm):
                    lm.kv_cache = types.SimpleNamespace(max_length=length, current_length=0)
                self.sample_rate = sr
                self.forward_calls = 0

            def build_prompt_cache(self, **kwargs):
                return {"mode": "fake", "kwargs": kwargs}

            def generate_with_prompt_cache(self, *, target_text, **kwargs):
                layer = self.base_lm["layers"][0]
                x = torch.full((len(target_text), 128), 0.05, dtype=torch.bfloat16)
                hidden = layer["down_proj"](F.silu(layer["gate_proj"](layer["q_proj"](x))))  # Linear int8 sungguhan
                self.forward_calls += 1
                n = int(sr * max(0.6, len(target_text) / 14.0))
                wave = 0.3 * torch.sin(torch.arange(n, dtype=torch.float32) * 0.03) + 0.0 * hidden.float().mean()
                return wave[None, :], None, None

        loaded = []

        class VoxCPM:
            @classmethod
            def from_pretrained(cls, path, **kwargs):
                model = types.SimpleNamespace(tts_model=TinyTTS(path))
                loaded.append((path, kwargs, model))
                return model

        fake_voxcpm = types.ModuleType("voxcpm")
        fake_voxcpm.VoxCPM = VoxCPM
        threads = torch.get_num_threads()
        self.addCleanup(torch.set_num_threads, threads)
        checks = []
        real_check = te.int8_kernel_child_check

        def child_check():  # uji kernel sungguhan di proses terpisah, hasilnya dicatat
            checks.append((real_check(), len(loaded)))
            return checks[-1][0]

        env = {"DATA_DIR": str(tmp), "VOICES_DIR": "", "LEXICON_PATH": "", "MODEL_DIR": str(model_dir),
               "MEMORY_CHECK": "0", "LOW_MEMORY": "", "VOXCPM_MAX_LENGTH": ""}
        with mock.patch.dict(os.environ, env), mock.patch.dict(sys.modules, {"voxcpm": fake_voxcpm}), \
                mock.patch.object(te, "STORAGE", te.configure_storage()), \
                mock.patch.object(te, "int8_kernel_child_check", side_effect=child_check):
            engine = te.VoxCPMEngine(te.VoiceRegistry(voices), dtype="auto", threads=2, memory_check=False,
                                     lock_path=tmp / "engine.lock", low_memory=True, max_length=2048)
            try:
                self.assertEqual(len(checks), 1)
                (ok, detail), models_before = checks[0]
                self.assertTrue(ok, detail)
                self.assertEqual(models_before, 0, "uji kernel berjalan sebelum model dimuat")
                self.assertRegex(detail, r"panggilan kernel cocok|jalur cepat tidak dipakai")
                self.assertEqual(te._SELFTEST_MARKER, iq.SELFTEST_MARKER)
                path, kwargs, model = loaded[0]
                tts = model.tts_model
                self.assertEqual(kwargs, {"load_denoiser": False, "optimize": False, "device": "cpu"})
                self.assertIn("len2048", Path(path).name)
                info = engine.info()
                json.dumps(info)
                self.assertEqual((info["low_memory"], info["low_memory_scope"], info["max_length"]), (True, "lm", 2048))
                self.assertEqual(info["quantized_layers"], LM_LINEARS)
                self.assertGreater(info["quantized_saved_bytes"], 0)
                self.assertEqual(info["int8_matmul"], "fast" if iq.fast_kernel_available() else "fallback")
                self.assertFalse([w for w in info["warnings"] if "Uji kernel int8" in w], info["warnings"])
                self.assertEqual(len(quantized(tts.base_lm)) + len(quantized(tts.residual_lm)), LM_LINEARS)
                self.assertEqual(quantized(tts.feat_encoder), {})
                self.assertIs(type(tts.stop_proj), nn.Linear)
                voice = engine.registry.get("default")
                audio = engine.generate_chunk("Halo semuanya.", voice, te.SynthesisOptions(), 3, "ref_continuation")
                self.assertEqual(audio.dtype, np.float32)
                self.assertGreater(audio.size, sr // 2)
                self.assertEqual(tts.forward_calls, 1)
            finally:
                te.release_engine_lock()


@unittest.skipUnless(HAVE_TORCH, "torch tidak terpasang (uji int8 hanya jalan dengan torch CPU)")
class KernelCapabilityTest(unittest.TestCase):
    """Jalur cepat hanya di CPU tempat kernel tervektorisasi (x86 AVX2/AVX512, aarch64 NEON)."""

    def test_scalar_x86_uses_dequantization_and_logs_once(self):
        with cpu_capability("DEFAULT"):
            with self.assertLogs("tts.int8", logging.INFO) as logs:
                self.assertFalse(iq.fast_kernel_available())
                self.assertFalse(iq.fast_kernel_available())
            self.assertEqual(len([line for line in logs.output if "tidak tervektorisasi" in line]), 1, logs.output)
            layer = iq.Int8WeightOnlyLinear.from_linear(nn.Linear(256, 64).to(torch.bfloat16))
            self.assertFalse(layer.use_fast)
            x = torch.randn(4, 256).to(torch.bfloat16)
            with torch.inference_mode(), mock.patch.object(iq, "_INT8_MM", side_effect=AssertionError("dipanggil")):
                layer(x)
            stats = iq.quantize_model(make_model(torch.bfloat16), "lm")
            self.assertEqual((stats.fast_kernel, stats.matmul), (False, "fallback"))
        # "NO AVX" = nama DEFAULT x86 di sebagian versi torch (docstring get_cpu_capability).
        for name, machine in (("NO AVX", "x86_64"), ("DEFAULT", "ppc64le"), ("DEFAULT", "s390x")):
            with self.subTest(capability=name, machine=machine), cpu_capability(name, machine):
                self.assertFalse(iq.fast_kernel_available())

    def test_vectorized_capabilities_keep_fast_path(self):
        if iq._kernel_op() is None:
            self.skipTest("kernel _weight_int8pack_mm tidak tersedia di torch ini")
        for name, machine in (("AVX2", "x86_64"), ("AVX512", "x86_64"), ("DEFAULT", "aarch64"), ("SVE256", "aarch64"),
                              (None, "x86_64")):
            with self.subTest(capability=name, machine=machine), cpu_capability(name, machine):
                self.assertTrue(iq.fast_kernel_available())

    def test_real_capability_is_reported(self):
        # Semua nilai torch.backends.cpu.get_cpu_capability() menurut docstring-nya (torch 2.10), huruf besar.
        known = ("DEFAULT", "NO AVX", "AVX2", "AVX512", "SVE256", "VSX", "Z VECTOR")
        self.assertIn(iq._cpu_capability(), known)


@unittest.skipUnless(HAVE_TORCH, "torch tidak terpasang (uji int8 hanya jalan dengan torch CPU)")
class KernelSelftestTest(unittest.TestCase):
    """``kernel_selftest`` (bentuk produksi) di proses ini dan lewat ``python int8_quant.py --selftest``."""

    def run_child(self, *args, **env):
        child_env = {**os.environ, "PYTHONDONTWRITEBYTECODE": "1", **env}
        proc = subprocess.run([sys.executable, iq.__file__, *args], capture_output=True, text=True, timeout=300,
                              env=child_env)
        lines = [line for line in proc.stdout.splitlines() if line.startswith(iq.SELFTEST_MARKER + " ")]
        result = json.loads(lines[-1][len(iq.SELFTEST_MARKER) + 1:]) if lines else None
        return proc, result

    def test_in_process_selftest_uses_kernel_for_every_case(self):
        real = iq._INT8_MM
        with cpu_capability("AVX2"):
            if not iq.fast_kernel_available():
                self.skipTest("kernel _weight_int8pack_mm tidak tersedia di torch ini")
            result = iq.kernel_selftest()
        json.dumps(result)
        self.assertTrue(result["ok"], result)
        self.assertTrue(result["fast"])
        cases = len(iq.SELFTEST_SHAPES) * (len(iq.SELFTEST_ROWS) + 3)
        self.assertEqual((result["calls"], result["problems"]), (cases, []))
        self.assertIs(iq._INT8_MM, real, "op asli dipulihkan setelah uji")

    def test_child_process_on_scalar_cpu_reports_fast_path_off(self):
        # Proses uji sungguhan dengan kapabilitas DEFAULT (x86 tanpa AVX2, kernel skalar): jalur cepat tidak dipakai,
        # jadi tidak ada yang bisa crash -> lulus. (Proses uji dengan kapabilitas asli dijalankan lewat engine di
        # VoxCPMEngineLowMemoryTorchTest.)
        if iq._machine() not in ("x86_64", "amd64"):
            self.skipTest("kapabilitas DEFAULT hanya bermakna skalar di x86")
        proc, result = self.run_child("--selftest", ATEN_CPU_CAPABILITY="default")
        self.assertEqual(proc.returncode, 0, proc.stdout + proc.stderr)
        self.assertIsNotNone(result, proc.stdout)
        self.assertEqual((result["ok"], result["fast"], result["capability"]), (True, False, "DEFAULT"), result)
        self.assertIn("tidak tervektorisasi", result["reason"])

    def test_selftest_main_output_and_usage(self):
        out = io.StringIO()
        with contextlib.redirect_stdout(out), cpu_capability("DEFAULT"):
            self.assertEqual(iq._selftest_main(["--selftest"]), 0)
        line = out.getvalue().strip()
        self.assertTrue(line.startswith(iq.SELFTEST_MARKER + " "), line)
        self.assertEqual(json.loads(line.split(" ", 1)[1])["fast"], False)
        with contextlib.redirect_stderr(io.StringIO()):
            self.assertEqual(iq._selftest_main(["--salah"]), 2)
        failing = {"ok": False, "fast": True, "calls": 1, "problems": ["N=256 K=2048 M=7: galat relatif 0.9"]}
        out = io.StringIO()
        with contextlib.redirect_stdout(out), mock.patch.object(iq, "kernel_selftest", return_value=failing):
            self.assertEqual(iq._selftest_main(["--selftest"]), 1)
        self.assertIn("galat relatif", out.getvalue())


if __name__ == "__main__":
    unittest.main()
