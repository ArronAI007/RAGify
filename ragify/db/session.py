"""Engine/session 工厂。默认数据库文件在 vectorstore/ragify.db（跟现有的
vectorstore/kbs.json 放在同一个目录，方便理解——都是"knowledge base 相关的
持久化状态"）。

get_engine() 按 database_url 缓存 engine（同一个 URL 只创建一次，连接池能
被复用）；测试用不同的 database_url 传进来就会拿到全新的、隔离的 engine。
"""

import os
from functools import lru_cache
from pathlib import Path

from sqlalchemy import create_engine, event
from sqlalchemy.engine import Engine
from sqlalchemy.orm import Session, sessionmaker

DEFAULT_DB_PATH = Path("vectorstore") / "ragify.db"


def default_database_url() -> str:
    # .env 里未填值时这个变量是空字符串而不是"不存在"，os.environ.get(key, default)
    # 只在 key 缺失时才会用 default，空字符串会被当成"已设置"直接返回，导致引擎
    # 拿一个空 URL 去连接——用 or 让空字符串也走默认值。
    return os.environ.get("RAGIFY_DATABASE_URL") or f"sqlite:///{DEFAULT_DB_PATH}"


@lru_cache(maxsize=8)
def get_engine(database_url: str) -> Engine:
    if database_url.startswith("sqlite:///"):
        db_file = database_url[len("sqlite:///"):]
        if db_file != ":memory:":
            Path(db_file).parent.mkdir(parents=True, exist_ok=True)
    connect_args = {"check_same_thread": False} if database_url.startswith("sqlite:") else {}
    engine = create_engine(database_url, connect_args=connect_args)
    if database_url.startswith("sqlite:"):
        _configure_sqlite(engine, is_memory=database_url == "sqlite:///:memory:")
    return engine


def _configure_sqlite(engine: Engine, is_memory: bool) -> None:
    @event.listens_for(engine, "connect")
    def _set_sqlite_pragma(dbapi_connection, connection_record):
        cursor = dbapi_connection.cursor()
        try:
            # 并发写入时等待锁而不是立即抛 database is locked
            cursor.execute("PRAGMA busy_timeout=5000")
            if not is_memory:
                # WAL 允许读不阻塞写、写不阻塞读
                cursor.execute("PRAGMA journal_mode=WAL")
        finally:
            cursor.close()


@lru_cache(maxsize=8)
def _get_session_factory(database_url: str):
    return sessionmaker(
        bind=get_engine(database_url),
        autoflush=False,
        autocommit=False,
        expire_on_commit=False,
    )


def get_session(database_url: str | None = None) -> Session:
    url = database_url or default_database_url()
    return _get_session_factory(url)()
