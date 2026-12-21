import logging
import threading
from typing import Any

from fastapi import APIRouter, Depends, HTTPException

from ragify.api.dependencies import require_membership, require_role
from ragify.api.schemas import SystemSettingsRequest
from ragify.config import get_config
from ragify.config.providers import get_provider, list_providers
from ragify.core.security.secrets import encrypt_api_key, mask_api_key, resolve_api_key
from ragify.core.managers.tenant_manager import Membership

logger = logging.getLogger("ragify.api.routers.settings")

router = APIRouter()
_settings_lock = threading.Lock()


def _key_info(cfg, section: str) -> dict[str, Any]:
    try:
        key = resolve_api_key(cfg, section)
    except Exception as e:
        logger.warning("解析 %s API Key 失败: %s", section, e)
        key = None
    return {
        "api_key_set": bool(key),
        "api_key_masked": mask_api_key(key) if key else None,
    }


def _build_settings(cfg) -> dict[str, Any]:
    return {
        "llm": {
            "provider": cfg.get("llm.provider", ""),
            "model_name": cfg.get("llm.model_name", ""),
            "base_url": cfg.get("llm.base_url", ""),
            "temperature": cfg.get("llm.temperature", 0.7),
            "max_tokens": cfg.get("llm.max_tokens", 1024),
            **_key_info(cfg, "llm"),
        },
        "embeddings": {
            "provider": cfg.get("embeddings.provider", ""),
            "model_name": cfg.get("embeddings.model_name", ""),
            "base_url": cfg.get("embeddings.base_url", ""),
            "dimensions": cfg.get("embeddings.dimensions", 1024),
            **_key_info(cfg, "embeddings"),
        },
        "vectorstore": {
            "type": cfg.get("vectorstore.type", "faiss"),
            "persist_directory": cfg.get("vectorstore.persist_directory", "./vectorstore"),
            "collection_name": cfg.get("vectorstore.collection_name", "ragify_documents"),
            "embedding_dimensions": cfg.get("vectorstore.embedding_dimensions", 1024),
        },
        "retrieval": {
            "k": cfg.get("retrieval.k", 3),
            "score_threshold": cfg.get("retrieval.score_threshold", 0.7),
            "chunk_size": cfg.get("retrieval.chunk_size", 1000),
            "chunk_overlap": cfg.get("retrieval.chunk_overlap", 100),
        },
        "multimodal": {
            "enabled": bool(cfg.get("multimodal.enabled", True)),
        },
        "providers": list_providers(),
    }


@router.get("/api/tenants/{tenant_id}/settings")
def get_settings(
    tenant_id: str,
    membership: Membership = Depends(require_membership),
) -> dict:
    return _build_settings(get_config())


@router.put("/api/tenants/{tenant_id}/settings")
def update_settings(
    tenant_id: str,
    body: SystemSettingsRequest,
    membership: Membership = Depends(require_role("OWNER", "ADMIN")),
) -> dict:
    llm_provider = get_provider(body.llm.provider)
    if llm_provider is None:
        raise HTTPException(status_code=400, detail=f"不支持的 LLM 供应商: {body.llm.provider}")
    embed_provider = get_provider(body.embeddings.provider)
    if embed_provider is None or not embed_provider.get("embeddings_supported"):
        raise HTTPException(status_code=400, detail=f"不支持的嵌入模型供应商: {body.embeddings.provider}")

    llm_model = body.llm.model_name.strip()
    embed_model = body.embeddings.model_name.strip()
    if not llm_model:
        raise HTTPException(status_code=400, detail="LLM 模型名称不能为空")
    if not embed_model:
        raise HTTPException(status_code=400, detail="嵌入模型名称不能为空")

    llm_base_url = (body.llm.base_url or "").strip() or llm_provider.get("llm_base_url", "")
    embed_base_url = (body.embeddings.base_url or "").strip() or embed_provider.get("embeddings_base_url", "")
    if not llm_base_url:
        raise HTTPException(status_code=400, detail="LLM Base URL 不能为空")
    if not embed_base_url:
        raise HTTPException(status_code=400, detail="嵌入模型 Base URL 不能为空")

    if body.vectorstore.type not in ("faiss", "chromadb"):
        raise HTTPException(status_code=400, detail=f"不支持的向量库类型: {body.vectorstore.type}")
    if body.retrieval.chunk_overlap >= body.retrieval.chunk_size:
        raise HTTPException(status_code=400, detail="分块重叠必须小于分块大小")

    cfg = get_config()
    with _settings_lock:
        old_llm_provider = cfg.get("llm.provider")
        cfg.update("llm.provider", body.llm.provider)
        cfg.update("llm.model_name", llm_model)
        cfg.update("llm.base_url", llm_base_url)
        cfg.update("llm.temperature", body.llm.temperature)
        cfg.update("llm.max_tokens", body.llm.max_tokens)
        llm_key_env = llm_provider.get("llm_api_key_env")
        if llm_key_env:
            cfg.update("llm.api_key_env", llm_key_env)
        else:
            cfg.remove("llm.api_key_env")
        if body.llm.api_key and body.llm.api_key.strip():
            cfg.update("llm.api_key_encrypted", encrypt_api_key(body.llm.api_key.strip()))
            cfg.remove("llm.api_key")
        elif old_llm_provider != body.llm.provider:
            cfg.remove("llm.api_key_encrypted")
            cfg.remove("llm.api_key")

        old_embed_provider = cfg.get("embeddings.provider")
        cfg.update("embeddings.provider", body.embeddings.provider)
        cfg.update("embeddings.model_name", embed_model)
        cfg.update("embeddings.base_url", embed_base_url)
        cfg.update("embeddings.dimensions", body.embeddings.dimensions)
        embed_key_env = embed_provider.get("llm_api_key_env")
        if embed_key_env:
            cfg.update("embeddings.api_key_env", embed_key_env)
        else:
            cfg.remove("embeddings.api_key_env")
        if body.embeddings.api_key and body.embeddings.api_key.strip():
            cfg.update("embeddings.api_key_encrypted", encrypt_api_key(body.embeddings.api_key.strip()))
            cfg.remove("embeddings.api_key")
        elif old_embed_provider != body.embeddings.provider:
            cfg.remove("embeddings.api_key_encrypted")
            cfg.remove("embeddings.api_key")

        cfg.update("vectorstore.type", body.vectorstore.type)
        cfg.update("vectorstore.persist_directory", body.vectorstore.persist_directory)
        cfg.update("vectorstore.collection_name", body.vectorstore.collection_name)
        cfg.update("vectorstore.embedding_dimensions", body.vectorstore.embedding_dimensions)

        cfg.update("retrieval.k", body.retrieval.k)
        cfg.update("retrieval.score_threshold", body.retrieval.score_threshold)
        cfg.update("retrieval.chunk_size", body.retrieval.chunk_size)
        cfg.update("retrieval.chunk_overlap", body.retrieval.chunk_overlap)
        cfg.update("multimodal.enabled", body.multimodal.enabled)

        cfg.save()
        return _build_settings(cfg)
