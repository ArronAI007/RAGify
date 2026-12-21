"""API Key 的加解密与掩码展示。

加密使用 Fernet（AES-128-CBC + HMAC）。主密钥优先级：
1. 环境变量 RAGIFY_CONFIG_SECRET（多实例部署时配置相同值）
2. 本地持久化密钥文件 vectorstore/.config_secret（权限 600，目录已被 git 忽略）
"""

import base64
import hashlib
import logging
import os
import secrets as _secrets
from pathlib import Path

from cryptography.fernet import Fernet, InvalidToken

logger = logging.getLogger("ragify.core.security.secrets")

ENC_PREFIX = "enc:v1:"
_SECRET_FILE = Path("vectorstore") / ".config_secret"


def _master_secret() -> str:
    env_secret = os.environ.get("RAGIFY_CONFIG_SECRET")
    if env_secret:
        return env_secret
    if _SECRET_FILE.exists():
        content = _SECRET_FILE.read_text(encoding="utf-8").strip()
        if content:
            return content
    _SECRET_FILE.parent.mkdir(parents=True, exist_ok=True)
    token = _secrets.token_urlsafe(48)
    _SECRET_FILE.write_text(token, encoding="utf-8")
    try:
        os.chmod(_SECRET_FILE, 0o600)
    except OSError:
        logger.warning("无法设置密钥文件权限: %s", _SECRET_FILE)
    return token


def _fernet() -> Fernet:
    key = base64.urlsafe_b64encode(hashlib.sha256(_master_secret().encode("utf-8")).digest())
    return Fernet(key)


def encrypt_api_key(plain: str) -> str:
    return ENC_PREFIX + _fernet().encrypt(plain.encode("utf-8")).decode("ascii")


def decrypt_api_key(value: str) -> str:
    if not value.startswith(ENC_PREFIX):
        raise ValueError("API Key 不是受支持的加密格式")
    try:
        return _fernet().decrypt(value[len(ENC_PREFIX):].encode("ascii")).decode("utf-8")
    except InvalidToken as e:
        raise ValueError("API Key 解密失败（主密钥可能已变化）") from e


def mask_api_key(key: str | None) -> str | None:
    if not key:
        return None
    if len(key) <= 8:
        return "****"
    return f"{key[:3]}****{key[-4:]}"


def resolve_api_key(config, section: str) -> str | None:
    """按 加密配置 > 环境变量(api_key_env) > 明文配置 的顺序解析 API Key。"""
    encrypted = config.get(f"{section}.api_key_encrypted")
    if encrypted:
        try:
            return decrypt_api_key(encrypted)
        except Exception as e:
            raise RuntimeError(f"{section} API Key 解密失败: {e}") from e
    env_name = config.get(f"{section}.api_key_env")
    if env_name:
        env_value = os.environ.get(env_name)
        if env_value:
            return env_value
    plain = config.get(f"{section}.api_key")
    if plain:
        return plain
    return None
