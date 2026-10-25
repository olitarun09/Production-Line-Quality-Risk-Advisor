"""Dashboard tests: every page runs without exceptions (Streamlit AppTest), and key inputs behave (PRD 19.3)."""
from streamlit.testing.v1 import AppTest

PAGES = ["views/home.py", "views/dataset.py", "views/statistics.py", "views/models.py", "views/prediction.py",
         "views/inspection.py", "views/explainability.py", "views/reports.py"]


def run(page=None, timeout=600):
    at = AppTest.from_file("app.py", default_timeout=timeout)
    at.run()
    if page:
        at.switch_page(page)
        at.run()
    return at


def test_every_page_renders_without_errors():
    for page in PAGES:
        at = run(page)
        assert not at.exception, f"{page}: {at.exception}"
        assert at.title or any("qa-hero" in m.value for m in at.markdown), page


def test_inspection_capacity_changes_the_top_k_list():
    at = run("views/inspection.py")
    at.number_input[0].set_value(10).run()
    assert at.metric[0].label == "Precision@10"
    at.number_input[0].set_value(100).run()
    assert at.metric[0].label == "Precision@100"


def page_text(at):
    return " ".join(m.value for m in at.markdown)


def test_simulator_scores_a_worn_tool_high_and_normal_running_low():
    at = run("views/prediction.py")
    assert "High risk" in page_text(at)
    next(b for b in at.button if b.label == "Lower-risk state").click().run()
    assert "Low risk" in page_text(at)


def test_capacity_k_decides_whether_to_inspect():
    at = run("views/prediction.py")
    assert "inside K = 25" in page_text(at)
    at.slider(key="sim_k").set_value(1).run()
    assert "outside K = 1" in page_text(at)


def test_sliders_are_bounded_to_the_observed_operating_range():
    at = run("views/prediction.py")
    torque = at.slider(key="sim_Torque [Nm]")
    assert torque.min == 3.0 and torque.max == 77.0
