# SPDX-License-Identifier: Apache-2.0
import pytest

from mini_gpt_sovits import webui


fastapi = pytest.importorskip("fastapi")
testclient = pytest.importorskip("fastapi.testclient")


def test_page_answers_get_and_head_only() -> None:
    app = fastapi.FastAPI()
    webui.mount(app)
    client = testclient.TestClient(app)

    page = client.get("/")
    assert page.status_code == 200
    assert page.headers["content-type"].startswith("text/html")
    assert page.text == webui.PAGE.read_text(encoding="utf-8")
    assert client.head("/").status_code == 200
    assert client.post("/").status_code == 405
