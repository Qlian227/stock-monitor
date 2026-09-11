"""Web 设置页配置存储测试：settings 表优先于 env。"""
from stock_monitor import analyzer
from stock_monitor.db import get_setting, set_setting


def test_set_and_get_setting(tmp_db):
    assert get_setting("llm_api_key") is None
    set_setting("llm_api_key", "sk-test-1234")
    assert get_setting("llm_api_key") == "sk-test-1234"
    set_setting("llm_api_key", "sk-updated")  # 覆盖
    assert get_setting("llm_api_key") == "sk-updated"


def test_llm_config_db_overrides_env(tmp_db, monkeypatch):
    monkeypatch.setenv("LLM_BASE_URL", "https://env.example.com/v1")
    monkeypatch.setenv("LLM_MODEL", "env-model")
    monkeypatch.setenv("LLM_API_KEY", "env-key")
    analyzer.get_settings.cache_clear()

    # 无 DB 覆盖时用 env
    cfg = analyzer.llm_config()
    assert cfg["base_url"] == "https://env.example.com/v1"
    assert cfg["api_key"] == "env-key"

    # DB 覆盖优先生效
    set_setting("llm_base_url", "https://web.example.com/v4")
    set_setting("llm_model", "web-model")
    set_setting("llm_api_key", "web-key")
    cfg = analyzer.llm_config()
    assert cfg["base_url"] == "https://web.example.com/v4"
    assert cfg["model"] == "web-model"
    assert cfg["api_key"] == "web-key"
    analyzer.get_settings.cache_clear()


def test_normalize_base_url():
    from stock_monitor.analyzer import normalize_base_url

    assert normalize_base_url("https://open.bigmodel.cn/api/paas/v4") == "https://open.bigmodel.cn/api/paas/v4"
    assert normalize_base_url("https://open.bigmodel.cn/api/paas/v4/") == "https://open.bigmodel.cn/api/paas/v4"
    assert normalize_base_url("https://open.bigmodel.cn/api/paas/v4/chat/completions") == "https://open.bigmodel.cn/api/paas/v4"
    assert normalize_base_url("https://api.deepseek.com/v1/chat/completions/") == "https://api.deepseek.com/v1"
    assert normalize_base_url("  https://api.deepseek.com/v1  ") == "https://api.deepseek.com/v1"
