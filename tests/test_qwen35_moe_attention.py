import ast
import inspect
import os
import unittest
from unittest import mock

import torch

from enginetailor.backends import attention
from enginetailor.backends import qwen35_moe as qwen_backend


class Qwen35MoeAttentionTest(unittest.TestCase):
    def tearDown(self):
        attention.reset_qwen35_batched_attention_sessions()

    def test_qwen_backend_uses_only_a_local_import_and_call(self):
        tree = ast.parse(inspect.getsource(qwen_backend.full_attention))
        imports = [node for node in ast.walk(tree) if isinstance(node, ast.ImportFrom)]
        self.assertEqual(len(imports), 1)
        self.assertEqual(imports[0].module, "enginetailor.backends.attention")
        sentinel = object()
        with mock.patch.object(
            attention, "qwen35_full_attention", return_value=sentinel
        ) as dispatch:
            args = (object(), object(), object(), object())
            self.assertIs(qwen_backend.full_attention(*args), sentinel)
            dispatch.assert_called_once_with(*args)

    def test_batched_attention_is_default_on_with_exact_rollback(self):
        env = dict(os.environ)
        env.pop("ENGINETAILOR_QWEN35_BATCHED_ATTENTION", None)
        with mock.patch.dict(os.environ, env, clear=True):
            self.assertTrue(attention.qwen35_batched_attention_enabled())
            os.environ["ENGINETAILOR_QWEN35_BATCHED_ATTENTION"] = "1"
            self.assertTrue(attention.qwen35_batched_attention_enabled())
            os.environ["ENGINETAILOR_QWEN35_BATCHED_ATTENTION"] = "0"
            self.assertFalse(attention.qwen35_batched_attention_enabled())

    def test_full_nhd_page_view_recovers_bf16_native_state_without_copy(self):
        state = torch.arange(2 * 32 * 2 * 4, dtype=torch.bfloat16).reshape(
            2, 32, 2, 4
        )
        sliced_hnd = state[:, :17].transpose(1, 2)
        page, max_context = attention.qwen35_full_nhd_page_view(sliced_hnd)
        self.assertEqual(max_context, 32)
        self.assertEqual(page.shape, state.shape)
        self.assertEqual(page.stride(), state.stride())
        self.assertEqual(page.data_ptr(), state.data_ptr())
        self.assertEqual(page.dtype, torch.bfloat16)
        self.assertTrue(torch.equal(page, state))

    def test_full_nhd_page_view_rejects_non_native_layout(self):
        packed = torch.empty(2, 2, 17, 4).contiguous()
        with self.assertRaisesRegex(ValueError, "native contiguous NHD"):
            attention.qwen35_full_nhd_page_view(packed)

    def test_exact_gqa_and_head_dim_contract(self):
        q = torch.empty(16, 32, 1, 256, dtype=torch.bfloat16)
        k = torch.empty(16, 2, 3, 256, dtype=torch.bfloat16)
        v = torch.empty_like(k)
        attention._validate_qwen35_batched_attention(q, k, v)
        with self.assertRaisesRegex(ValueError, "Hq=32, Hkv=2"):
            attention._validate_qwen35_batched_attention(q[:, :16], k, v)
        with self.assertRaisesRegex(ValueError, "head_dim=256"):
            attention._validate_qwen35_batched_attention(
                q[..., :128], k[..., :128], v[..., :128]
            )

    def test_blackwell_hd256_page16_hazard_and_page_ladder(self):
        self.assertTrue(attention.qwen35_known_bad_hd256_page16(16, 256, 10))
        self.assertFalse(attention.qwen35_known_bad_hd256_page16(32, 256, 10))
        self.assertFalse(attention.qwen35_known_bad_hd256_page16(16, 128, 10))
        self.assertFalse(attention.qwen35_known_bad_hd256_page16(16, 256, 9))
        self.assertEqual(attention.qwen35_safe_page_size(32896, 256, 10), 64)
        self.assertEqual(attention.qwen35_safe_page_size(22, 256, 10), 2)
        self.assertEqual(attention.qwen35_safe_page_size(16, 256, 10), 8)

    def test_page_metadata_tracks_live_length_without_cross_row_aliasing(self):
        indptr, indices, last = attention.qwen35_paged_metadata(
            batch_size=2,
            max_context=128,
            page_size=64,
            seq_len=65,
            device=torch.device("cpu"),
        )
        self.assertEqual(indptr.tolist(), [0, 2, 4])
        self.assertEqual(indices.tolist(), [0, 1, 2, 3])
        self.assertEqual(last.tolist(), [1, 1])
        indptr, indices, last = attention.qwen35_paged_metadata(
            batch_size=2,
            max_context=128,
            page_size=64,
            seq_len=64,
            device=torch.device("cpu"),
        )
        self.assertEqual(indptr.tolist(), [0, 1, 2])
        self.assertEqual(indices.tolist(), [0, 2])
        self.assertEqual(last.tolist(), [64, 64])

    def test_session_reset_releases_cached_state(self):
        attention._QWEN35_BATCHED_ATTN_SESSIONS[(0, 16, 32896, torch.bfloat16)] = (
            object()
        )
        attention.reset_qwen35_batched_attention_sessions()
        self.assertEqual(attention._QWEN35_BATCHED_ATTN_SESSIONS, {})


if __name__ == "__main__":
    unittest.main()
