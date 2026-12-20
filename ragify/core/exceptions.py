"""业务异常定义。"""


class InsufficientKnowledgeError(RuntimeError):
    """知识库中没有检索到足够依据来回答用户问题。"""
