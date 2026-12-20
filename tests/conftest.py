"""测试只接触隔离数据库。未标记 integration 的用例在套接字层禁用外网。"""

import socket

import pytest

from stock_monitor import db
from stock_monitor.config import get_settings


@pytest.fixture(scope="session", autouse=True)
def isolated_service(tmp_path_factory):
    # 用例结束后仍在收尾的异步任务也不应回到个人库或读取真实模型凭据。
    with pytest.MonkeyPatch.context() as mp:
        mp.setenv("DB_PATH", str(tmp_path_factory.mktemp("service") / "empty.db"))
        mp.setenv("SCHEDULER_ENABLED", "false")
        mp.setenv("LLM_API_KEY", "")
        # 评测进程可能设置了独立行情目录。测试应跟随各自的临时库，防止跨用例污染。
        mp.setenv("MARKET_DATA_DIR", "")
        get_settings.cache_clear()
        db.init_db()
        yield
        get_settings.cache_clear()


@pytest.fixture(autouse=True)
def no_network(request, monkeypatch):
    if request.node.get_closest_marker("integration"):
        return
    connect = socket.socket.connect

    def offline(sock, address, *args):
        if sock.family in (socket.AF_INET, socket.AF_INET6):
            raise OSError("离线测试不可访问外网")
        return connect(sock, address, *args)

    monkeypatch.setattr(socket.socket, "connect", offline)


@pytest.fixture
def tmp_db(monkeypatch, tmp_path):
    """每个测试独立临时库，测试后清理配置缓存。"""
    monkeypatch.setenv("DB_PATH", str(tmp_path / "test.db"))
    get_settings.cache_clear()
    db.init_db()
    yield tmp_path / "test.db"
    get_settings.cache_clear()
