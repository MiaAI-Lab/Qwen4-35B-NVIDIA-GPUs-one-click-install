"""Regression tests for serve_openai.py reliability, streaming, caching, and metadata fixes."""

import asyncio
import json
import re
import sys
import types
import unittest
from pathlib import Path
from unittest import mock

TOOLS_DIR = Path(__file__).resolve().parent.parent / "tools"
if str(TOOLS_DIR) not in sys.path:
    sys.path.insert(0, str(TOOLS_DIR))

import serve_openai  # noqa: E402
import token_budget  # noqa: E402


class _FakeSeqIds:
    def __init__(self, seq_len):
        self.seq_len = seq_len


class _FakeJob:
    def __init__(self, input_ids, **kwargs):
        self.sequences = [types.SimpleNamespace(sequence_ids=_FakeSeqIds(int(input_ids.shape[-1])))]


class _FakeInputIds:
    def __init__(self, n):
        self.shape = (1, n)


class _FakeTokenizer:
    eos_token_id = 248044

    def __init__(self, prompt_len=100):
        self._prompt_len = prompt_len

    def hf_chat_template(self, messages, **kwargs):
        return _FakeInputIds(self._prompt_len)


class _FakeErrorGenerator:
    def __init__(self, err):
        self._err = err
        self._done = False

    def enqueue(self, job):
        self._done = False

    def num_remaining_jobs(self):
        return 0 if self._done else 1

    def iterate(self):
        self._done = True
        return [{"stage": "error", "eos": True, "error": self._err}]


class _FakeNoEosGenerator:
    def __init__(self):
        self._done = False

    def enqueue(self, job):
        self._done = False

    def num_remaining_jobs(self):
        return 0 if self._done else 1

    def iterate(self):
        self._done = True
        return [{"stage": "prefill", "curr_progress": 50, "eos": False}]


class ServeOpenAiFixesTest(unittest.TestCase):
    def test_reap_failed_job_error_raises_instead_of_finish_length(self):
        fake_exl3 = types.ModuleType("exllamav3")
        fake_exl3.Job = _FakeJob
        fake_presets = types.ModuleType("exllamav3.generator.sampler.presets")
        fake_presets.ComboSampler = lambda **kw: kw
        fake_gen_mod = types.ModuleType("exllamav3.generator")
        fake_sampler_mod = types.ModuleType("exllamav3.generator.sampler")

        gen = _FakeErrorGenerator(RuntimeError("CUDA out of memory"))
        tok = _FakeTokenizer(prompt_len=62222)
        with mock.patch.dict(
            sys.modules,
            {
                "exllamav3": fake_exl3,
                "exllamav3.generator": fake_gen_mod,
                "exllamav3.generator.sampler": fake_sampler_mod,
                "exllamav3.generator.sampler.presets": fake_presets,
            },
        ), mock.patch.dict(serve_openai.stats, {"context_length": 131072}):
            with self.assertRaisesRegex(RuntimeError, "CUDA out of memory"):
                serve_openai.generate_full(
                    gen, tok, [{"role": "user", "content": "hi"}],
                    16384, 1.0, 0.95, 20, None, None,
                )

    def test_missing_eos_raises_instead_of_finish_length(self):
        fake_exl3 = types.ModuleType("exllamav3")
        fake_exl3.Job = _FakeJob
        fake_presets = types.ModuleType("exllamav3.generator.sampler.presets")
        fake_presets.ComboSampler = lambda **kw: kw
        fake_gen_mod = types.ModuleType("exllamav3.generator")
        fake_sampler_mod = types.ModuleType("exllamav3.generator.sampler")

        gen = _FakeNoEosGenerator()
        tok = _FakeTokenizer(prompt_len=1000)
        with mock.patch.dict(
            sys.modules,
            {
                "exllamav3": fake_exl3,
                "exllamav3.generator": fake_gen_mod,
                "exllamav3.generator.sampler": fake_sampler_mod,
                "exllamav3.generator.sampler.presets": fake_presets,
            },
        ), mock.patch.dict(serve_openai.stats, {"context_length": 131072}):
            with self.assertRaisesRegex(RuntimeError, "without EOS"):
                serve_openai.generate_full(
                    gen, tok, [{"role": "user", "content": "hi"}],
                    16384, 1.0, 0.95, 20, None, None,
                )

    def test_models_endpoint_reports_context_length_and_window(self):
        req = types.SimpleNamespace(app={"tokenizer": None})
        with mock.patch.dict(serve_openai.stats, {"context_length": 131072}):
            resp = asyncio.run(serve_openai.models(req))
        payload = json.loads(resp.text)
        row = payload["data"][0]
        self.assertEqual(row["max_model_len"], 131072)
        self.assertEqual(row["context_length"], 131072)
        self.assertEqual(row["context_window"], 131072)

    def test_overflow_error_matches_openai_and_dsh_patterns(self):
        with self.assertRaises(ValueError) as ctx_err:
            token_budget.clamp_max_tokens(135000, 16384, 131072)
        msg = str(ctx_err.exception)
        self.assertRegex(msg, re.compile(r"maximum context length is \d+ tokens", re.I))
        self.assertRegex(msg, re.compile(r"exceeds the model'?s maximum context length", re.I))

    def test_streaming_overflow_returns_http_400_before_sse(self):
        class _FakeReq:
            app = {"generator": None, "tokenizer": _FakeTokenizer(prompt_len=140000), "max_body_mb": 64}

            async def json(self):
                return {"messages": [{"role": "user", "content": "hi"}], "stream": True, "max_tokens": 16384}

        with mock.patch.dict(serve_openai.stats, {"context_length": 131072}):
            resp = asyncio.run(serve_openai.chat_completions(_FakeReq()))
        self.assertEqual(resp.status, 400)
        body = json.loads(resp.text)
        self.assertEqual(body["error"]["code"], "context_length_exceeded")

    def test_image_embedding_cache_reuses_same_embedding_across_turns(self):
        serve_openai._IMAGE_EMB_CACHE.clear()
        calls = []

        class _FakeVM:
            def get_image_embeddings(self, tokenizer, image):
                idx = len(calls)
                calls.append(image)
                return types.SimpleNamespace(first_index=1000000 + idx * 100, text_alias=f"<$EMB_{idx}$>")

        vm = _FakeVM()
        url_a = "data:image/png;base64,AAA"
        url_b = "data:image/png;base64,BBB"
        with mock.patch.object(serve_openai, "decode_image", side_effect=lambda u: f"IMG({u})"):
            e1 = serve_openai._get_image_embeddings_cached(vm, None, [url_a])
            e2 = serve_openai._get_image_embeddings_cached(vm, None, [url_a, url_b])
            e3 = serve_openai._get_image_embeddings_cached(vm, None, [url_a, url_a])

        self.assertIs(e1[0], e2[0])
        self.assertIs(e1[0], e3[0])
        self.assertIsNot(e3[0], e3[1])
        self.assertEqual(len(calls), 3)
        serve_openai._IMAGE_EMB_CACHE.clear()

    def test_image_embedding_cache_handles_25_plus_and_over_capacity_without_keyerror(self):
        serve_openai._IMAGE_EMB_CACHE.clear()
        calls = []

        class _FakeVM:
            def get_image_embeddings(self, tokenizer, image):
                idx = len(calls)
                calls.append(image)
                return types.SimpleNamespace(first_index=2000000 + idx * 100, text_alias=f"<$EMB_{idx}$>")

        vm = _FakeVM()
        try:
            # 1) 25 distinct images across repeated turns fit within default capacity (64)
            #    with zero crashes and zero re-encodes on follow-up turns.
            urls_25 = [f"data:image/png;base64,IMG{i:03d}" for i in range(25)]
            with mock.patch.object(serve_openai, "decode_image", side_effect=lambda u: f"IMG({u})"):
                turn1 = serve_openai._get_image_embeddings_cached(vm, None, urls_25)
                turn2 = serve_openai._get_image_embeddings_cached(vm, None, urls_25)
            self.assertEqual(len(turn1), 25)
            self.assertEqual(len(turn2), 25)
            self.assertEqual(len(calls), 25)
            for a, b in zip(turn1, turn2):
                self.assertIs(a, b)

            # 2) More images than cache capacity must never raise KeyError on follow-up
            #    turns, and must only re-encode the evicted tail (N - cap) per turn.
            serve_openai._IMAGE_EMB_CACHE.clear()
            calls.clear()
            urls_70 = [f"data:image/png;base64,BIG{i:03d}" for i in range(70)]
            with mock.patch.object(serve_openai, "decode_image", side_effect=lambda u: f"IMG({u})"):
                t1 = serve_openai._get_image_embeddings_cached(vm, None, urls_70)
                self.assertEqual(len(t1), 70)
                self.assertEqual(len(calls), 70)
                t2 = serve_openai._get_image_embeddings_cached(vm, None, urls_70)
                self.assertEqual(len(t2), 70)
                self.assertEqual(len(calls), 70 + (70 - serve_openai._IMAGE_EMB_CACHE_MAX))
                for a, b in zip(t1[6:], t2[6:]):
                    self.assertIs(a, b)
                t3 = serve_openai._get_image_embeddings_cached(vm, None, urls_70)
                self.assertEqual(len(t3), 70)

            # 3) Concurrent eviction between snapshot and gen_lock still never raises KeyError.
            serve_openai._IMAGE_EMB_CACHE.clear()
            calls.clear()
            urls_3 = [f"data:image/png;base64,RACE{i}" for i in range(3)]

            def _evicting_decode(u):
                serve_openai._IMAGE_EMB_CACHE.clear()
                return f"IMG({u})"

            with mock.patch.object(serve_openai, "decode_image", side_effect=lambda u: f"IMG({u})"):
                base = serve_openai._get_image_embeddings_cached(vm, None, urls_3[:2])
            with mock.patch.object(serve_openai, "decode_image", side_effect=_evicting_decode):
                raced = serve_openai._get_image_embeddings_cached(vm, None, urls_3)
            self.assertEqual(len(raced), 3)
            self.assertIs(raced[0], base[0])
            self.assertIs(raced[1], base[1])
            self.assertEqual(len(calls), 3)
        finally:
            serve_openai._IMAGE_EMB_CACHE.clear()

    def test_streaming_reasoning_preserves_whitespace_only_chunks(self):
        written = []

        class _FakeStreamResp:
            def __init__(self, headers=None):
                self.headers = headers

            async def prepare(self, req):
                return self

            async def write(self, data):
                written.append(data.decode("utf-8"))

            async def write_eof(self):
                return None

        def _fake_generate_full(*args, **kwargs):
            on_text = kwargs.get("on_text")
            for ch in ["\n", "Add margin-bottom", " ", "to ", "#person-form", "\n", "and ", "the", " ", "ul", "</think>", "\nDone."]:
                if on_text:
                    on_text(ch)
            return ("Add margin-bottom to #person-form\nand the ul</think>\nDone.", [], "stop", 50, 12,
                    "Add margin-bottom to #person-form\nand the ul", "Done.", 0)

        class _FakeReq:
            app = {"generator": object(), "tokenizer": _FakeTokenizer(prompt_len=50), "max_body_mb": 64}
            transport = types.SimpleNamespace(is_closing=lambda: False)

            async def json(self):
                return {"messages": [{"role": "user", "content": "hi"}], "stream": True, "max_tokens": 1024}

        with mock.patch.object(serve_openai.web, "StreamResponse", _FakeStreamResp), \
             mock.patch.object(serve_openai, "generate_full", side_effect=_fake_generate_full), \
             mock.patch.dict(serve_openai.stats, {"context_length": 131072}):
            asyncio.run(serve_openai.chat_completions(_FakeReq()))

        rsn_parts, txt_parts = [], []
        for frame in written:
            if frame.startswith("data: {"):
                obj = json.loads(frame[len("data: "):])
                for c in obj.get("choices") or []:
                    d = c.get("delta") or {}
                    if "reasoning_content" in d:
                        rsn_parts.append(d["reasoning_content"])
                    if "content" in d:
                        txt_parts.append(d["content"])
        self.assertEqual("".join(rsn_parts), "Add margin-bottom to #person-form\nand the ul")
        self.assertEqual("".join(txt_parts), "Done.")

    def test_load_vision_uses_pinned_fallback_when_free_vram_is_low(self):
        load_calls = []

        class _FakeVM:
            def load(self, **kw):
                load_calls.append(kw)

        class _FakeModel:
            @staticmethod
            def from_config(config, component=None):
                return _FakeVM()

        fake_exl3 = types.ModuleType("exllamav3")
        fake_exl3.Model = _FakeModel
        fake_torch = types.ModuleType("torch")
        fake_torch.cuda = types.SimpleNamespace(
            is_available=lambda: True,
            device_count=lambda: 1,
            mem_get_info=lambda idx: (int(0.8 * 1024 ** 3), int(16 * 1024 ** 3)),
            empty_cache=lambda: None,
        )
        cfg = types.SimpleNamespace(
            vision=object(),
            infer_params=types.SimpleNamespace(vision_pinned=False),
        )
        saved_vision = dict(serve_openai.vision)
        try:
            with mock.patch.dict(sys.modules, {"exllamav3": fake_exl3, "torch": fake_torch}), \
                 mock.patch.dict("os.environ", {}, clear=False):
                vm = serve_openai.load_vision(cfg, 1048576)
            self.assertIsNotNone(vm)
            self.assertTrue(cfg.infer_params.vision_pinned)
            self.assertEqual(load_calls, [{"device": "cuda:0", "progressbar": True}])
            self.assertEqual(serve_openai.vision["reason"], "ok (pinned)")
        finally:
            serve_openai.vision.clear()
            serve_openai.vision.update(saved_vision)


if __name__ == "__main__":
    unittest.main()
