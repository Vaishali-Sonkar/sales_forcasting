from streamlit.testing.v1 import AppTest

from salesiq.data import ROOT


def test_pages():
    app = AppTest.from_file(str(ROOT / "app.py"), default_timeout=45).run()
    for page in app.sidebar.radio[0].options:
        app.sidebar.radio[0].set_value(page).run()
        assert not app.exception and not app.error, page
        if page == "Sales forecasting":
            app.slider[0].set_value(60).run()
            assert len(app.get("download_button")) == 1
            app.radio[0].set_value("Weekly").run()
            assert app.dataframe[0].value.Days.sum() == 60
            app.radio[0].set_value("Monthly").run()
            assert app.warning and not app.error and len(app.dataframe[0].value) == 3
        if page == "Historical analytics":
            app.multiselect[0].select("West").run()
            assert not app.error and not app.exception
        if page == "Model performance":
            assert len(app.dataframe) >= 9
