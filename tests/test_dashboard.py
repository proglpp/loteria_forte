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
