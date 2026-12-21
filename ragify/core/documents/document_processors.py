from typing import List, Dict, Any, Optional
from langchain_core.documents import Document
from langchain_text_splitters import (
    RecursiveCharacterTextSplitter,
    CharacterTextSplitter,
    MarkdownTextSplitter,
    TokenTextSplitter
)
from ragify.config import get_config
import hashlib
import re
import logging

logger = logging.getLogger("ragify.core.documents.document_processors")


class DocumentProcessor:
    """
    文档处理器，负责文本分块、清理和预处理
    """
    
    def __init__(self):
        self.config = get_config()
        self.chunk_size = self.config.get("retrieval.chunk_size", 1000)
        self.chunk_overlap = self.config.get("retrieval.chunk_overlap", 100)
    
    def clean_text(self, text: str) -> str:
        """
        清理文本，移除多余的空白字符和换行符
        """
        # 移除多余的空白字符
        text = re.sub(r'\s+', ' ', text)
        # 保留段落结构的同时清理多余换行
        text = re.sub(r'\n\s*\n', '\n\n', text)
        # 去除首尾空白
        text = text.strip()
        return text
    
    def split_text(self, text: str, file_type: str = ".txt") -> List[str]:
        """
        根据文件类型选择合适的文本分块器
        """
        # 根据文件类型选择合适的分块器
        if file_type == ".md":
            text_splitter = MarkdownTextSplitter(
                chunk_size=self.chunk_size,
                chunk_overlap=self.chunk_overlap
            )
        elif file_type in [".txt", ".pdf", ".docx", ".doc"]:
            text_splitter = RecursiveCharacterTextSplitter(
                chunk_size=self.chunk_size,
                chunk_overlap=self.chunk_overlap,
                separators=["\n\n", "\n", " ", "", ". ", "! ", "? "]
            )
        else:
            # 默认使用递归字符分块器
            text_splitter = RecursiveCharacterTextSplitter(
                chunk_size=self.chunk_size,
                chunk_overlap=self.chunk_overlap
            )
        
        return text_splitter.split_text(text)
    
    def process_document(self, document: Document) -> List[Document]:
        """
        处理单个文档，返回分块后的文档列表
        """
        # 清理文本
        cleaned_text = self.clean_text(document.page_content)
        
        # 获取文件类型
        file_type = document.metadata.get("file_type", ".txt")
        
        # 分块文本
        chunks = self.split_text(cleaned_text, file_type)
        
        # 创建分块文档
        chunk_docs = []
        for i, chunk in enumerate(chunks):
            # 复制原始元数据并添加分块信息
            metadata = document.metadata.copy()
            metadata["chunk_index"] = i
            metadata["chunk_total"] = len(chunks)
            metadata["chunk_size"] = len(chunk)
            
            chunk_doc = Document(page_content=chunk, metadata=metadata)
            chunk_docs.append(chunk_doc)
        
        return chunk_docs
    
    def process_documents(self, documents: List[Document]) -> List[Document]:
        """处理多个文档，自动去除内容完全相同的重复分块"""
        processed_docs: list[Document] = []
        seen_hashes: set[str] = set()

        for doc in documents:
            chunk_docs = self.process_document(doc)
            for chunk in chunk_docs:
                content_hash = hashlib.sha256(
                    chunk.page_content.encode("utf-8")
                ).hexdigest()
                if content_hash in seen_hashes:
                    continue
                seen_hashes.add(content_hash)
                processed_docs.append(chunk)

        return processed_docs
    
    def filter_documents(self, documents: List[Document], min_length: int = 20) -> List[Document]:
        """
        过滤过短的文档
        """
        return [doc for doc in documents if len(doc.page_content.strip()) >= min_length]


class MultiModalDocumentProcessor:
    """
    多模态文档处理器，处理包含文本和图像的混合内容
    """
    
    def __init__(self):
        self.config = get_config()
        self.document_processor = DocumentProcessor()
        self.multimodal_enabled = self.config.get("multimodal.enabled", True)
    
    def is_multimodal(self, document: Document) -> bool:
        """
        判断文档是否为多模态文档
        """
        file_type = document.metadata.get("file_type", "").lower()
        return file_type in [".jpg", ".jpeg", ".png", ".gif"] or \
               "image" in document.metadata
    
    def process_multimodal_document(self, document: Document) -> List[Document]:
        """
        处理多模态文档
        """
        if not self.is_multimodal(document):
            # 非多模态文档，使用常规处理器
            return self.document_processor.process_document(document)

        # 对于图像文档，我们可能需要特殊处理
        # 这里简单地将图像信息作为内容处理
        # 在实际应用中，可能需要提取图像特征或使用OCR

        # 使用新的元数据字典，避免修改原始对象
        new_metadata = document.metadata.copy()
        new_metadata["is_multimodal"] = True

        # 如果有OCR文本，可以在这里处理
        ocr_text = document.metadata.get("ocr_text", "")
        if ocr_text:
            # 如果有OCR文本，使用它作为内容并分块
            original_content = document.page_content
            ocr_document = Document(page_content=ocr_text, metadata=new_metadata)
            chunk_docs = self.document_processor.process_document(ocr_document)

            # 将原始内容合并到第一个分块，创建新的 Document 对象
            if chunk_docs:
                first_chunk = chunk_docs[0]
                merged_content = f"[IMAGE] {original_content}\n\nOCR文本: {ocr_text}\n\n{first_chunk.page_content}"
                chunk_docs[0] = Document(
                    page_content=merged_content,
                    metadata=first_chunk.metadata.copy()
                )

            return chunk_docs
        else:
            # 没有单独 OCR 文本（例如图片本身内容就是 OCR 文本或元数据）时，
            # 仍走常规分块流程，保证 chunk_index / chunk_total 等元数据完整
            chunk_docs = self.document_processor.process_document(
                Document(page_content=document.page_content, metadata=new_metadata)
            )
            for chunk in chunk_docs:
                chunk.metadata["is_multimodal"] = True
            return chunk_docs
    
    def process_multimodal_documents(self, documents: List[Document]) -> List[Document]:
        """
        处理多个多模态文档
        """
        if not self.multimodal_enabled:
            # 如果多模态未启用，使用常规处理器
            return self.document_processor.process_documents(documents)
        
        processed_docs = []
        for doc in documents:
            chunk_docs = self.process_multimodal_document(doc)
            processed_docs.extend(chunk_docs)
        
        # 过滤短文档
        return self.document_processor.filter_documents(processed_docs)
