"""Tests for the ExLlamaV3 v1.7.0 GatedResidual EXL3 projection shim (#694)."""

from __future__ import annotations

import contextlib
import sys
import types
import unittest
from pathlib import Path
from unittest import mock

TOOLS = Path(__file__).resolve().parent.parent / "tools"
if str(TOOLS) not in sys.path:
    sys.path.insert(0, str(TOOLS))


class _FakeTensor:
    def __init__(self, name, shape, device="cuda:0", dtype="half"):
        self.name = name
        self.shape = shape
        self.device = device
        self.dtype = dtype
        self.transposed = False
        self.is_contiguous = False

    @property
    def T(self):
        t = _FakeTensor(self.name, (self.shape[1], self.shape[0]), self.device, self.dtype)
        t.transposed = not self.transposed
        return t

    def to(self, device=None, dtype=None):
        t = _FakeTensor(self.name, self.shape, device or self.device, dtype or self.dtype)
        t.transposed = self.transposed
        return t

    def contiguous(self):
        self.is_contiguous = True
        return self


class _FakeDevice:
    def __init__(self, spec: str):
        self.type = spec.split(":")[0]
        self.spec = spec

    def __eq__(self, other):
        return isinstance(other, _FakeDevice) and self.spec == other.spec


class _FakeTorch(types.ModuleType):
    half = "torch.float16"
    Tensor = _FakeTensor

    class cuda:
        @staticmethod
        def is_available():
            return True

    @staticmethod
    def device(spec):
        return _FakeDevice(spec)


class _FakeSTC:
    def __init__(self, dense_keys=(), exl3_prefixes=(), trellis_shapes=None):
        self.dense_keys = set(dense_keys)
        self.exl3_prefixes = set(exl3_prefixes)
        self.trellis_shapes = dict(trellis_shapes or {})
        self.eager_entries = 0
        self.get_tensor_calls = []

    def has_tensor(self, key):
        return key in self.dense_keys

    def has_tensor_group(self, prefix, group):
        return prefix in self.exl3_prefixes

    def find_stc(self, key):
        return self

    def get_tensor_meta(self, key):
        return {key: {"shape": self.trellis_shapes[key]}}

    @contextlib.contextmanager
    def eager_load(self):
        self.eager_entries += 1
        yield

    def get_tensor(self, key, device, no_defer=False, arena=True):
        self.get_tensor_calls.append((key, device, no_defer, arena))
        if key not in self.dense_keys:
            raise ValueError(f"Required tensor {key} not found")
        return _FakeTensor(key, (16, 16), device=device)


def _install_fake_exl3(gated_cls, linear_cls):
    exl3 = types.ModuleType("exllamav3")
    modules = types.ModuleType("exllamav3.modules")
    hc = types.ModuleType("exllamav3.modules.hyperconnections")
    hc.GatedResidual = gated_cls
    lin = types.ModuleType("exllamav3.modules.linear")
    lin.Linear = linear_cls
    modules.hyperconnections = hc
    modules.linear = lin
    exl3.modules = modules
    return {
        "torch": _FakeTorch("torch"),
        "exllamav3": exl3,
        "exllamav3.modules": modules,
        "exllamav3.modules.hyperconnections": hc,
        "exllamav3.modules.linear": lin,
    }


def _import_serve_openai():
    """Import serve_openai without requiring aiohttp to be installed in test env."""
    fake_aiohttp = types.ModuleType("aiohttp")
    fake_aiohttp.web = types.SimpleNamespace()
    with mock.patch.dict(sys.modules, {"aiohttp": fake_aiohttp}):
        sys.modules.pop("serve_openai", None)
        import serve_openai
        return serve_openai


class GatedResidualPatchTest(unittest.TestCase):
    def test_noop_when_engine_already_has_load_proj_weight(self):
        serve_openai = _import_serve_openai()

        class Base:
            def load(self, device, **kwargs):
                pass

        class ModernGatedResidual(Base):
            @staticmethod
            def _load_proj_weight(config, key_prefix, device):
                return "upstream"

            def load(self, device, keep_source_weights=False, **kwargs):
                return "upstream-load"

        fake_mods = _install_fake_exl3(ModernGatedResidual, object)
        with mock.patch.dict(sys.modules, fake_mods):
            patched = serve_openai._patch_exl3_gated_residual()
            self.assertFalse(patched)
            self.assertEqual(ModernGatedResidual._load_proj_weight(None, "", None), "upstream")

    def test_loads_exl3_quantized_projections_and_dense_fallback(self):
        serve_openai = _import_serve_openai()
        linear_events = []

        class FakeLinear:
            def __init__(self, config, key, in_f, out_f, qmap=None, pad_to=128):
                self.key = key
                self.in_f = in_f
                self.out_f = out_f
                self.qmap = qmap
                self.pad_to = pad_to
                self.unloaded = False
                self.inner = types.SimpleNamespace(
                    get_weight_tensor=lambda: _FakeTensor(key, (in_f, out_f))
                )
                linear_events.append(("init", key, in_f, out_f, qmap, pad_to))

            def load(self, device):
                linear_events.append(("load", self.key, device))

            def unload(self):
                self.unloaded = True
                linear_events.append(("unload", self.key))

        class Base:
            def load(self, device, **kwargs):
                self.base_loaded = device

        class LegacyGatedResidual(Base):
            def __init__(self, config, key, use_combine=True):
                self.config = config
                self.key = key
                self.use_combine = use_combine
                self.prepared = None

            def load(self, device, keep_source_weights=False, **kwargs):
                raise AssertionError("unpatched load should not run")

            def _prepare(self, down, up, inject, keep_source_weights):
                self.prepared = (down, up, inject, keep_source_weights)

        fake_mods = _install_fake_exl3(LegacyGatedResidual, FakeLinear)
        with mock.patch.dict(sys.modules, fake_mods):
            patched = serve_openai._patch_exl3_gated_residual()
            self.assertTrue(patched)

            key = "model.language_model.layers.0.attn_hyper_connection"
            stc = _FakeSTC(
                dense_keys={
                    f"{key}.hc_norm.weight",
                    f"{key}.block_inject_weight.weight",
                },
                exl3_prefixes={
                    f"{key}.input_mix_weight_down",
                    f"{key}.input_mix_weight_up",
                },
                trellis_shapes={
                    f"{key}.input_mix_weight_down.trellis": (512, 8, 256),
                    f"{key}.input_mix_weight_up.trellis": (8, 512, 256),
                },
            )
            cfg = types.SimpleNamespace(stc=stc)
            dev = _FakeDevice("cuda:0")
            mod = LegacyGatedResidual(cfg, key, use_combine=True)
            mod.load(dev, keep_source_weights=False)

            self.assertEqual(mod.base_loaded, dev)
            self.assertEqual(stc.eager_entries, 2)
            down, up, inject, keep = mod.prepared
            self.assertEqual(down.shape, (128, 8192))
            self.assertTrue(down.transposed)
            self.assertTrue(down.is_contiguous)
            self.assertEqual(down.dtype, _FakeTorch.half)
            self.assertEqual(up.shape, (8192, 128))
            self.assertTrue(up.transposed)
            self.assertTrue(up.is_contiguous)
            self.assertEqual(inject.name, f"{key}.block_inject_weight.weight")
            self.assertFalse(keep)
            self.assertEqual(
                linear_events,
                [
                    ("init", f"{key}.input_mix_weight_down", 8192, 128, None, 16),
                    ("load", f"{key}.input_mix_weight_down", dev),
                    ("unload", f"{key}.input_mix_weight_down"),
                    ("init", f"{key}.input_mix_weight_up", 128, 8192, None, 16),
                    ("load", f"{key}.input_mix_weight_up", dev),
                    ("unload", f"{key}.input_mix_weight_up"),
                ],
            )

            # Dense checkpoints still take the direct get_tensor fast path.
            linear_events.clear()
            dense_key = "model.language_model.hyper_connection_mixer"
            dense_stc = _FakeSTC(
                dense_keys={
                    f"{dense_key}.hc_norm.weight",
                    f"{dense_key}.input_mix_weight_down.weight",
                    f"{dense_key}.input_mix_weight_up.weight",
                }
            )
            dense_mod = LegacyGatedResidual(types.SimpleNamespace(stc=dense_stc), dense_key, use_combine=False)
            dense_mod.load(dev)
            self.assertEqual(linear_events, [])
            self.assertEqual(dense_mod.prepared[0].name, f"{dense_key}.input_mix_weight_down.weight")
            self.assertEqual(dense_mod.prepared[1].name, f"{dense_key}.input_mix_weight_up.weight")
            self.assertIsNone(dense_mod.prepared[2])


if __name__ == "__main__":
    unittest.main()
