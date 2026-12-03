from pathlib import Path

import pytest
from streamlit.testing.v1 import AppTest

ROOT = Path(__file__).resolve().parent.parent


@pytest.mark.skipif(not (ROOT / "results/corrected_demo/index.json").exists(), reason="build corrected replays first")
def test_replay_controls_outcomes_and_historical_rounds():
    app = AppTest.from_file(str(ROOT / "app/streamlit_app.py")).run(timeout=30)
    assert not app.exception
    assert not any("**Your trial:**" in x.value for x in app.markdown)
    initial_cost = app.metric[2].value
    app.slider[0].set_value(30 if app.slider[0].value == 1 else 1).run()
    assert not app.exception
    assert app.metric[2].value != initial_cost
    app.checkbox[0].check().run()
    assert any("**Your trial:**" in x.value for x in app.markdown)
    for label in ["Uncertain best guess", "Failed recommendation"]:
        app.selectbox[0].select(label).run()
        assert not app.exception
        assert not app.checkbox[0].value
    board = next(x for x in app.selectbox if x.label == "Benchmark round")
    for label in board.options:
        next(x for x in app.selectbox if x.label == "Benchmark round").select(label).run()
        assert not app.exception
