from typing import List, Dict, Any, Optional, Union
import os
import subprocess
import sys
from ragify.config import get_config
import logging

logger = logging.getLogger("ragify.core.documents.document_loaders")

# 适配langchain 1.0.5版本的导入
try:
    # 从langchain-core导入Document
    from langchain_core.documents import Document
    
    # 从langchain-community导入加载器（langchain 1.0.5将这些移到了community包）
    from langchain_community.document_loaders import (
        TextLoader, Docx2txtLoader, 
        DirectoryLoader, UnstructuredFileLoader
    )
    # 尝试导入UnstructuredImageLoader
    try:
        from langchain_community.document_loaders import UnstructuredImageLoader
    except ImportError:
        # 如果不存在，保持为None
        UnstructuredImageLoader = None
except ImportError as e:
    logger.warning(f"警告: 无法导入langchain组件: {e}")
    # 如果langchain完全无法导入，定义必要的类以避免崩溃
    class Document:
        def __init__(self, page_content, metadata=None):
            self.page_content = page_content
            self.metadata = metadata or {}
    
    class TextLoader:
        def __init__(self, file_path, encoding="utf-8"):
            self.file_path = file_path
            self.encoding = encoding
        def load(self):
            with open(self.file_path, 'r', encoding=self.encoding) as f:
                content = f.read()
            return [Document(page_content=content, metadata={"source": self.file_path})]
    
    # 为其他加载器定义基本的回退实现
    class Docx2txtLoader(TextLoader):
        pass
    
    class DirectoryLoader:
        def __init__(self, *args, **kwargs):
            self.directory_path = args[0] if args else kwargs.get('directory_path', kwargs.get('path', '.'))
            self.glob = kwargs.get('glob', '**/*')
            self.loader_kwargs = kwargs.get('loader_kwargs', {})
            self.loaders = kwargs.get('loaders', {})
            self.show_progress = kwargs.get('show_progress', False)
            self.use_multithreading = kwargs.get('use_multithreading', True)
        def load(self):
            import glob
            files = glob.glob(os.path.join(self.directory_path, self.glob), recursive=True)
            files = [f for f in files if os.path.isfile(f)]
            documents = []
            for file in files:
                try:
                    ext = os.path.splitext(file)[1].lower()
                    if ext in self.loaders:
                        loader_cls, loader_kwargs = self.loaders[ext]
                        loader = loader_cls(file, **loader_kwargs)
                    elif ext == '.txt':
                        loader = TextLoader(file)
                    else:
                        continue  # 简化处理，只处理已知类型
                    documents.extend(loader.load())
                except Exception as e:
                    logger.exception(f"无法加载文件 {file}")
            return documents
    
    class UnstructuredFileLoader(TextLoader):
        pass
    
    UnstructuredImageLoader = None



_VISION_OCR_SOURCE = r"""
import Foundation
import Vision
import AppKit

let args = CommandLine.arguments
guard args.count >= 2 else { exit(2) }
let url = URL(fileURLWithPath: args[1])
guard let image = NSImage(contentsOf: url),
      let cgImage = image.cgImage(forProposedRect: nil, context: nil, hints: nil) else {
    fputs("cannot load image", stderr)
    exit(3)
}
let request = VNRecognizeTextRequest()
request.recognitionLevel = .accurate
request.usesLanguageCorrection = true
request.recognitionLanguages = ["zh-Hans", "en-US"]
let handler = VNImageRequestHandler(cgImage: cgImage, options: [:])
do {
    try handler.perform([request])
} catch {
    fputs("vision error: \(error)", stderr)
    exit(4)
}
let observations = request.results ?? []
let sorted = observations.sorted { a, b in
    let ay = a.boundingBox.midY
    let by = b.boundingBox.midY
    if abs(ay - by) > 0.01 { return ay > by }
    return a.boundingBox.minX < b.boundingBox.minX
}
var lines: [String] = []
for obs in sorted {
    if let top = obs.topCandidates(1).first {
        lines.append(top.string)
    }
}
print(lines.joined(separator: "\n"))
"""


def _ocr_with_vision(file_path: str) -> Optional[str]:
    """使用 macOS 原生 Vision 框架做中英文 OCR（无需额外安装 OCR 依赖）。"""
    if sys.platform != "darwin":
        return None
    import shutil
    swiftc = shutil.which("swiftc")
    if not swiftc:
        return None
    cache_dir = "vectorstore"
    os.makedirs(cache_dir, exist_ok=True)
    src_path = os.path.join(cache_dir, ".ocr_vision.swift")
    bin_path = os.path.join(cache_dir, ".ocr_vision")
    try:
        need_compile = not os.path.exists(bin_path) or not os.path.exists(src_path)
        if not need_compile:
            with open(src_path, "r", encoding="utf-8") as f:
                need_compile = f.read() != _VISION_OCR_SOURCE
        if need_compile:
            with open(src_path, "w", encoding="utf-8") as f:
                f.write(_VISION_OCR_SOURCE)
            result = subprocess.run(
                [swiftc, src_path, "-o", bin_path],
                capture_output=True, text=True, timeout=180,
            )
            if result.returncode != 0:
                logger.warning("编译 macOS Vision OCR helper 失败: %s", result.stderr[:500])
                return None
        result = subprocess.run(
            [bin_path, file_path], capture_output=True, text=True, timeout=180
        )
        if result.returncode != 0:
            logger.warning("Vision OCR 执行失败: %s", result.stderr[:500])
            return None
        text = result.stdout.strip()
        return text if text else None
    except Exception as e:
        logger.warning("Vision OCR 异常: %s", e)
        return None

class MultiModalDocumentLoader:
    """
    多模态文档加载器，支持文本、PDF、Word、图像等多种格式
    """
    
    def __init__(self):
        self.config = get_config()
        self.multimodal_enabled = self.config.get("multimodal.enabled", True)
        self.image_enabled = self.config.get("multimodal.image_processor.enabled", True)
    
    def load_file(self, file_path: str) -> List[Document]:
        """
        加载单个文件
        """
        file_ext = os.path.splitext(file_path)[1].lower()

        if not os.path.exists(file_path):
            raise FileNotFoundError(f"文件不存在: {file_path}")

        # 根据文件类型选择合适的加载器
        if file_ext in [".txt", ".md", ".html", ".htm", ".csv", ".json", ".xml"]:
            loader = TextLoader(file_path, encoding="utf-8")
        elif file_ext == ".pdf":
            return self._load_pdf(file_path)
        elif file_ext == ".docx" or file_ext == ".doc":
            loader = Docx2txtLoader(file_path)
        elif file_ext == ".pptx":
            return self._load_pptx(file_path)
        elif file_ext == ".xlsx":
            return self._load_xlsx(file_path)
        elif file_ext in [".jpg", ".jpeg", ".png", ".gif", ".bmp", ".webp", ".tiff", ".tif"]:
            return self._load_image(file_path)
        else:
            # 使用通用加载器作为后备
            loader = UnstructuredFileLoader(file_path)

        documents = loader.load()

        # 创建新的 Document 对象以避免修改原始对象
        result_docs = []
        for doc in documents:
            new_metadata = doc.metadata.copy()
            new_metadata["file_path"] = file_path
            new_metadata["file_type"] = file_ext
            new_metadata["source"] = file_path
            result_docs.append(Document(page_content=doc.page_content, metadata=new_metadata))

        return result_docs

    def _mineru_config(self) -> Optional[Dict[str, Any]]:
        """读取 MinerU 解析配置；未启用时返回 None。"""
        parser = str(self.config.get("pdf.parser") or "").strip().lower()
        api_url = str(self.config.get("pdf.mineru.api_url") or "").strip()
        if not api_url:
            api_url = os.environ.get("MINERU_API_URL", "").strip()
        if parser == "pdftext":
            return None
        if parser not in ("", "mineru"):
            raise RuntimeError(f"不支持的 PDF 解析器: {parser}（可选：pdftext、mineru）")
        if parser == "mineru" and not api_url:
            raise RuntimeError("pdf.parser=mineru 需要配置 MINERU_API_URL 或 pdf.mineru.api_url")
        if not api_url:
            return None
        api_key_env = self.config.get("pdf.mineru.api_key_env") or "MINERU_API_KEY"
        api_key = os.environ.get(api_key_env) or self.config.get("pdf.mineru.api_key")
        return {
            "api_url": api_url,
            "api_key": api_key,
            "timeout": float(self.config.get("pdf.mineru.timeout", 300)),
            "poll_interval": float(self.config.get("pdf.mineru.poll_interval", 1.0)),
        }

    def _load_pdf_with_mineru(self, file_path: str, mineru_config: Dict[str, Any]) -> str:
        from ragify.core.documents.mineru_client import MinerUClient

        client = MinerUClient(
            api_url=mineru_config["api_url"],
            api_key=mineru_config.get("api_key"),
            timeout=mineru_config["timeout"],
            poll_interval=mineru_config["poll_interval"],
        )
        return client.parse_pdf(file_path)

    def _load_pdf_with_pdftext(self, file_path: str) -> str:
        """Load PDF using pdftext (pypdfium2 backend)."""
        try:
            from pdftext.extraction import plain_text_output
        except ImportError as e:
            raise RuntimeError(
                "解析 PDF 需要 pdftext，请安装：uv pip install 'pdftext>=0.6.3' 'pypdfium2>=4.30.0'"
            ) from e

        try:
            content = plain_text_output(file_path, sort=True)
        except Exception as e:
            raise RuntimeError(f"解析 PDF 文件 {file_path} 失败: {e}") from e

        if not content or not content.strip():
            raise RuntimeError(f"PDF 未提取到任何文本（可能是扫描版 PDF）: {file_path}")

        return content

    def _load_pdf(self, file_path: str) -> List[Document]:
        """解析 PDF：配置 MinerU 时优先调用 MinerU 服务，失败则回退 pdftext。"""
        mineru_config = self._mineru_config()
        if mineru_config is not None:
            try:
                content = self._load_pdf_with_mineru(file_path, mineru_config)
                logger.info(f"MinerU loaded PDF: {file_path}")
                return [
                    Document(
                        page_content=content,
                        metadata={
                            "file_path": file_path,
                            "file_type": ".pdf",
                            "source": file_path,
                            "parser": "mineru",
                        },
                    )
                ]
            except Exception as e:
                logger.warning(f"MinerU 解析 PDF 失败，回退 pdftext: {file_path}: {e}")

        content = self._load_pdf_with_pdftext(file_path)
        logger.info(f"pdftext loaded PDF: {file_path}")
        return [
            Document(
                page_content=content,
                metadata={
                    "file_path": file_path,
                    "file_type": ".pdf",
                    "source": file_path,
                    "parser": "pdftext",
                },
            )
        ]

    def _load_pptx(self, file_path: str) -> List[Document]:
        """Load PPTX using python-pptx, extracting text from all slides."""
        from pptx import Presentation

        prs = Presentation(file_path)
        slides_text: list[str] = []
        for i, slide in enumerate(prs.slides, 1):
            lines: list[str] = []
            for shape in slide.shapes:
                if shape.has_text_frame:
                    for para in shape.text_frame.paragraphs:
                        text = para.text.strip()
                        if text:
                            lines.append(text)
                if shape.has_table:
                    table = shape.table
                    for row in table.rows:
                        row_text = " | ".join(
                            cell.text.strip() for cell in row.cells if cell.text.strip()
                        )
                        if row_text:
                            lines.append(row_text)
            if lines:
                slides_text.append(f"[Slide {i}]\n" + "\n".join(lines))

        if not slides_text:
            raise RuntimeError(f"PPTX 文件中未找到可提取的文本: {file_path}")

        content = "\n\n".join(slides_text)
        doc = Document(
            page_content=content,
            metadata={
                "file_path": file_path,
                "file_type": ".pptx",
                "source": file_path,
                "slide_count": len(prs.slides),
            },
        )
        return [doc]

    def _load_xlsx(self, file_path: str) -> List[Document]:
        """Load XLSX using openpyxl, extracting text from all cells."""
        import openpyxl

        wb = openpyxl.load_workbook(file_path, read_only=True, data_only=True)
        sheets_text: list[str] = []
        for sheet_name in wb.sheetnames:
            ws = wb[sheet_name]
            rows: list[str] = []
            for row in ws.iter_rows(values_only=True):
                cells = [str(c) if c is not None else "" for c in row]
                if any(c.strip() for c in cells):
                    rows.append(" | ".join(cells))
            if rows:
                sheets_text.append(f"[Sheet: {sheet_name}]\n" + "\n".join(rows))
        wb.close()

        if not sheets_text:
            raise RuntimeError(f"XLSX 文件中未找到可提取的数据: {file_path}")

        content = "\n\n".join(sheets_text)
        doc = Document(
            page_content=content,
            metadata={
                "file_path": file_path,
                "file_type": ".xlsx",
                "source": file_path,
                "sheet_count": len(wb.sheetnames),
            },
        )
        return [doc]

    def _load_image(self, file_path: str) -> List[Document]:
        """Load image — OCR if available, otherwise index by filename and metadata."""
        from PIL import Image

        img = Image.open(file_path)
        ext = os.path.splitext(file_path)[1].lower()
        width, height = img.size

        content = ""
        ocr_engine: Optional[str] = None

        # 1) pytesseract（若已安装 tesseract 及中文语言包）
        try:
            import pytesseract
            from PIL import ImageEnhance, ImageFilter

            if img.mode in ("RGBA", "LA", "P"):
                img = img.convert("RGB")
            gray = img.convert("L")
            enhanced = ImageEnhance.Contrast(gray).enhance(2.0)
            sharp = enhanced.filter(ImageFilter.SHARPEN)

            text = pytesseract.image_to_string(sharp, lang="chi_sim+eng")
            if text and text.strip():
                content = text.strip()
                ocr_engine = "pytesseract"
        except ImportError:
            logger.debug("pytesseract not installed, trying other OCR engines")
        except Exception as e:
            logger.debug(f"pytesseract OCR failed for {file_path}: {e}")

        # 2) macOS 原生 Vision OCR（截图/中文识别效果好，无需额外依赖）
        if not content:
            text = _ocr_with_vision(file_path)
            if text and text.strip():
                content = text.strip()
                ocr_engine = "vision"

        ocr_used = bool(ocr_engine)
        if ocr_used:
            logger.info(f"OCR({ocr_engine}) extracted {len(content)} chars from: {file_path}")
        else:
            basename = os.path.basename(file_path)
            content = (
                f"[Image: {basename}]\n"
                f"Dimensions: {width}x{height}\n"
                f"Format: {img.format or ext}\n"
                f"Mode: {img.mode}"
            )
            logger.info(f"No OCR text extracted, indexed by metadata: {file_path}")

        doc = Document(
            page_content=content,
            metadata={
                "file_path": file_path,
                "file_type": ext,
                "source": file_path,
                "width": width,
                "height": height,
                "format": img.format or ext,
                "ocr_used": ocr_used,
                "ocr_engine": ocr_engine,
            },
        )
        return [doc]

    def load_directory(self, directory_path: str, glob_pattern: str = "**/*") -> List[Document]:
        """
        加载目录中的所有文件
        """
        if not os.path.isdir(directory_path):
            raise NotADirectoryError(f"目录不存在: {directory_path}")

        # 手动遍历文件并加载
        import glob
        files = glob.glob(os.path.join(directory_path, glob_pattern), recursive=True)
        files = [f for f in files if os.path.isfile(f)]

        documents = []
        failures: list[str] = []
        for file_path in files:
            try:
                ext = os.path.splitext(file_path)[1].lower()
                if ext in ['.txt', '.md', '.html', '.htm', '.csv', '.json', '.xml']:
                    loader = TextLoader(file_path, encoding="utf-8")
                elif ext == '.pdf':
                    docs = self._load_pdf(file_path)
                    for doc in docs:
                        documents.append(doc)
                    continue
                elif ext == '.docx' or ext == '.doc':
                    loader = Docx2txtLoader(file_path)
                elif ext == '.pptx':
                    docs = self._load_pptx(file_path)
                    for doc in docs:
                        documents.append(doc)
                    continue
                elif ext == '.xlsx':
                    docs = self._load_xlsx(file_path)
                    for doc in docs:
                        documents.append(doc)
                    continue
                elif ext in ['.jpg', '.jpeg', '.png', '.gif', '.bmp', '.webp', '.tiff', '.tif']:
                    docs = self._load_image(file_path)
                    for doc in docs:
                        documents.append(doc)
                    continue
                else:
                    continue  # 跳过不支持的文件类型
                docs = loader.load()
                for doc in docs:
                    new_metadata = doc.metadata.copy()
                    new_metadata["file_path"] = file_path
                    new_metadata["file_type"] = ext
                    documents.append(Document(page_content=doc.page_content, metadata=new_metadata))
            except Exception as e:
                logger.exception(f"无法加载文件 {file_path}")
                failures.append(f"{os.path.basename(file_path)}: {e}")

        if failures:
            raise RuntimeError("以下文件加载失败: " + "; ".join(failures))

        return documents
    
    def load_from_config(self) -> List[Document]:
        """
        从配置中指定的数据目录加载文档
        """
        data_dir = self.config.get("base.data_dir", "./data")
        return self.load_directory(data_dir)


class ImageDocumentProcessor:
    """
    图像处理组件，专门处理图像文档
    """
    
    def __init__(self):
        self.config = get_config()
        self.max_size = self.config.get("multimodal.image_processor.max_size", 1024)
    
    def preprocess_image(self, image_path: str) -> Dict[str, Any]:
        """
        预处理图像文件
        """
        import PIL.Image
        from PIL import ImageOps
        
        # 打开并处理图像
        image = PIL.Image.open(image_path)
        
        # 调整图像大小
        image.thumbnail((self.max_size, self.max_size))
        
        # 转换为RGB模式（如果需要）
        if image.mode != "RGB":
            image = image.convert("RGB")
        
        # 返回图像信息
        return {
            "path": image_path,
            "width": image.width,
            "height": image.height,
            "mode": image.mode,
            "image": image
        }
    
    def extract_text_from_image(self, image_path: str) -> Optional[str]:
        """
        从图像中提取文本（OCR）
        注意：这需要额外安装pytesseract和Tesseract OCR
        """
        try:
            import pytesseract
            from PIL import Image
            
            image = Image.open(image_path)
            text = pytesseract.image_to_string(image, lang='chi_sim+eng')
            return text.strip()
        except ImportError:
            logger.warning("警告: pytesseract未安装，无法进行OCR提取")
            return None
        except Exception as e:
            logger.exception(f"OCR处理错误")
            return None
