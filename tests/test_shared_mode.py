from fastapi.testclient import TestClient

from stock_monitor.config import get_settings
from stock_monitor.main import app


def test_shared_model_hosts(tmp_db, monkeypatch):
    monkeypatch.setattr(get_settings(), "shared_mode", True)
    client = TestClient(app)
    for url, ok in [
        ("https://api.deepseek.com/v1", True),
        ("https://api.deepseek.com.example.org", False),
        ("http://localhost:8000", False),
    ]:
        res = client.post(
            "/settings/save",
            data={"base_url": url, "model": "m"},
            follow_redirects=False,
        )
        assert res.status_code == 303
        assert ("msg=" in res.headers["location"]) == ok


def test_shared_strategy_isolation(tmp_path):
    import runpy
    from pathlib import Path

    gateway = runpy.run_path(
        str(Path(__file__).resolve().parents[1] / "scripts/share.py")
    )
    builtins = tmp_path / "core"
    builtins.mkdir()
    (builtins / "v1.md").write_text("original")
    (builtins / "v2.md").write_text("personal")
    alice, bob = tmp_path / "alice", tmp_path / "bob"
    for folder in (alice, bob):
        gateway["link_strategies"](folder, builtins)
        assert not (folder / "v2.md").exists()
    (alice / "v2.md").write_text("private")
    (builtins / "v1.md").write_text("updated")
    gateway["link_strategies"](alice, builtins)
    assert (alice / "v2.md").read_text() == "private"
    assert (alice / "v1.md").read_text() == (bob / "v1.md").read_text() == "updated"
    assert not (bob / "v2.md").exists()
