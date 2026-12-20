"""Run every Streamlit page headlessly with streamlit.testing and check for exceptions + key behaviour."""
import pytest
from pathlib import Path
from streamlit.testing.v1 import AppTest

ROOT = Path(__file__).resolve().parent.parent

PAGES = ["dashboard", "upload", "library", "chat", "summarizer", "compare", "insights", "settings"]


@pytest.fixture
def env(monkeypatch, tmp_path):
    monkeypatch.setenv("RESEARCHGPT_VECTOR_DIR", str(tmp_path / "vs"))
    monkeypatch.setenv("LLM_PROVIDER", "none")
    monkeypatch.setenv("EMBEDDING_BACKEND", "hashing")
    from src.ui import get_workspace
    get_workspace.clear()
    yield
    get_workspace.clear()


def run(page):
    """Start the real app.py (st.navigation) and switch to the given page, like a user clicking the nav link."""
    at = AppTest.from_file(str(ROOT / "app.py"), default_timeout=60).run()
    assert not at.exception, at.exception
    if page != "dashboard":
        at.switch_page(f"pages/{page}.py").run()
    return at


@pytest.mark.parametrize("page", PAGES)
def test_pages_render_empty_library(env, page):
    at = run(page)
    assert not at.exception, at.exception


def load_samples():
    at = run("upload")
    next(b for b in at.button if "sample" in b.label).click()
    at.run()
    assert not at.exception
    return at


def test_upload_page_loads_samples_and_validates(env):
    at = load_samples()
    assert len(at.success) == 2
    from src.ui import get_workspace
    assert get_workspace().store.stats()["documents"] == 2


@pytest.mark.parametrize("page", PAGES)
def test_pages_render_with_documents(env, page):
    load_samples()
    at = run(page)
    assert not at.exception, at.exception


def test_chat_flow_and_no_evidence(env):
    load_samples()
    at = run("chat")
    at.chat_input[0].set_value("Which satellite imagery was used for the wheat yield forecasts?").run()
    assert not at.exception
    assert len(at.chat_message) >= 2
    assert any("retrieval-only" in m.value.lower() for m in at.markdown)
    at.chat_input[0].set_value("What is the capital of France?").run()
    assert any("could not find sufficient evidence" in w.value for w in at.warning)


def test_summarizer_and_compare_buttons(env):
    load_samples()
    at = run("summarizer")
    next(b for b in at.button if b.label == "Generate").click()
    at.run()
    assert not at.exception and at.subheader and "Summary" in at.subheader[0].value
    at = run("compare")
    next(b for b in at.button if b.label == "Compare").click()
    at.run()
    assert not at.exception and at.subheader and "Comparison" in at.subheader[0].value


def test_library_remove_button(env):
    load_samples()
    at = run("library")
    next(b for b in at.button if b.label == "Remove").click()
    at.run()
    from src.ui import get_workspace
    assert get_workspace().store.stats()["documents"] == 1


def test_settings_actions(env):
    load_samples()
    at = run("settings")
    next(b for b in at.button if "Test LLM" in b.label).click()
    at.run()
    assert any("GROQ_API_KEY" in e.value for e in at.error)
    next(b for b in at.button if "Rebuild" in b.label).click()
    at.run()
    assert not at.exception and any("Rebuilt" in s.value for s in at.success)


def test_session_mode_isolates_libraries(monkeypatch, tmp_path):
    monkeypatch.setenv("WORKSPACE_MODE", "session")
    monkeypatch.setenv("LLM_PROVIDER", "none")
    monkeypatch.setenv("EMBEDDING_BACKEND", "hashing")
    monkeypatch.setenv("RESEARCHGPT_VECTOR_DIR", str(tmp_path / "shared_should_stay_empty"))
    from src.ui import get_workspace
    get_workspace.clear()
    a = AppTest.from_file(str(ROOT / "app.py"), default_timeout=60).run()
    a.switch_page("pages/upload.py").run()
    next(b for b in a.button if "sample" in b.label).click()
    a.run()
    b = AppTest.from_file(str(ROOT / "app.py"), default_timeout=60).run()
    b.switch_page("pages/library.py").run()
    assert not a.exception and not b.exception
    assert a.session_state["_workspace"].store.stats()["documents"] == 2
    assert b.session_state["_workspace"].store.stats()["documents"] == 0
    assert any("empty" in i.value.lower() for i in b.info)
    assert not (tmp_path / "shared_should_stay_empty" / "meta.json").exists()
    get_workspace.clear()
