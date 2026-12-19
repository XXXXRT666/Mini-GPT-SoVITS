# SPDX-License-Identifier: Apache-2.0
"""The page --webui serves at /: one self-contained HTML file on /v1/audio/speech, shared by the PyTorch and MLX servers."""

from __future__ import annotations

from pathlib import Path

lazy from fastapi import FastAPI
lazy from fastapi.responses import HTMLResponse


PAGE = Path(__file__).with_name("index.html")


def mount(app: FastAPI) -> None:
    page = PAGE.read_text(encoding="utf-8")

    @app.api_route("/", methods=["GET", "HEAD"], include_in_schema=False)
    async def webui() -> HTMLResponse:
        return HTMLResponse(page)
