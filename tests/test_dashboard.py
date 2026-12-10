import sys
from types import SimpleNamespace

import auth_ui
import dashboard


def test_dashboard_opens_streamlit_without_authentication(monkeypatch):
    page_config = {}
    lotofacil_opened = []

    monkeypatch.setattr(dashboard.st, "set_page_config", lambda **kwargs: page_config.update(kwargs))
    monkeypatch.setattr(dashboard.st.sidebar, "radio", lambda *args, **kwargs: "Lotofácil")
    monkeypatch.setattr(
        auth_ui,
        "require_authenticated",
        lambda: (_ for _ in ()).throw(AssertionError("Authentication must stay disabled")),
    )
    monkeypatch.setitem(
        sys.modules,
        "lotofacil_dashboard",
        SimpleNamespace(run_lotofacil_dashboard=lambda: lotofacil_opened.append(True)),
    )

    dashboard.run_dashboard()

    assert page_config == {"page_title": "Meu Palpite", "layout": "wide"}
    assert lotofacil_opened == [True]


def test_basic_draw_cache_refreshes_when_data_version_changes(monkeypatch):
    load_count = []

    class FakeLoader:
        def __init__(self, path):
            pass

        def load_data(self):
            load_count.append(len(load_count) + 1)
            return f"draws-{len(load_count)}"

    monkeypatch.setattr(dashboard, "LotomaniaDataLoader", FakeLoader)
    monkeypatch.setattr(dashboard, "build_statistics_report", lambda draws: f"stats-{draws}")

    first = dashboard.load_basic_draws((1, 10))
    cached = dashboard.load_basic_draws((1, 10))
    updated = dashboard.load_basic_draws((2, 20))

    assert first == cached == ("draws-1", "stats-draws-1")
    assert updated == ("draws-2", "stats-draws-2")
    assert load_count == [1, 2]
