"""测试公共 fixture：隔离的临时数据库。"""
import pytest

from stock_monitor import db
from stock_monitor.config import get_settings


@pytest.fixture
def tmp_db(monkeypatch, tmp_path):
    """每个测试独立临时库，测试后清理配置缓存。"""
    monkeypatch.setenv("DB_PATH", str(tmp_path / "test.db"))
    get_settings.cache_clear()
    db.init_db()
    yield tmp_path / "test.db"
    get_settings.cache_clear()
