#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""API Key 加解密与掩码测试。"""

import os
import sys
import unittest
from pathlib import Path
from unittest.mock import MagicMock, patch

sys.path.insert(0, str(Path(__file__).parent.parent.parent))

from ragify.core.security.secrets import (
    ENC_PREFIX,
    decrypt_api_key,
    encrypt_api_key,
    mask_api_key,
    resolve_api_key,
)


class TestSecrets(unittest.TestCase):
    def test_encrypt_decrypt_roundtrip(self):
        with patch.dict(os.environ, {"RAGIFY_CONFIG_SECRET": "unit-test-secret"}, clear=False):
            token = encrypt_api_key("sk-1234567890abcdef")
            self.assertTrue(token.startswith(ENC_PREFIX))
            self.assertNotIn("sk-1234567890abcdef", token)
            self.assertEqual(decrypt_api_key(token), "sk-1234567890abcdef")

    def test_decrypt_with_wrong_secret_fails(self):
        with patch.dict(os.environ, {"RAGIFY_CONFIG_SECRET": "secret-a"}, clear=False):
            token = encrypt_api_key("sk-abcdefgh")
        with patch.dict(os.environ, {"RAGIFY_CONFIG_SECRET": "secret-b"}, clear=False):
            with self.assertRaises(ValueError):
                decrypt_api_key(token)

    def test_mask_api_key(self):
        self.assertIsNone(mask_api_key(None))
        self.assertEqual(mask_api_key("short"), "****")
        self.assertEqual(mask_api_key("sk-1234567890abcd"), "sk-****abcd")

    def test_resolve_api_key_prefers_encrypted(self):
        with patch.dict(
            os.environ,
            {"RAGIFY_CONFIG_SECRET": "unit-test-secret", "TEST_ENV_KEY": "from-env"},
            clear=False,
        ):
            encrypted = encrypt_api_key("from-config")
            values = {
                "llm.api_key_encrypted": encrypted,
                "llm.api_key_env": "TEST_ENV_KEY",
            }
            cfg = MagicMock()
            cfg.get.side_effect = lambda key, default=None: values.get(key, default)
            self.assertEqual(resolve_api_key(cfg, "llm"), "from-config")

    def test_resolve_api_key_falls_back_to_env(self):
        with patch.dict(os.environ, {"TEST_ENV_KEY": "from-env"}, clear=False):
            values = {"llm.api_key_encrypted": None, "llm.api_key_env": "TEST_ENV_KEY"}
            cfg = MagicMock()
            cfg.get.side_effect = lambda key, default=None: values.get(key, default)
            self.assertEqual(resolve_api_key(cfg, "llm"), "from-env")


if __name__ == "__main__":
    unittest.main()
