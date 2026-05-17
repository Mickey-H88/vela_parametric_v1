"""
Vela Parametric v1 — stateless FastAPI Monte Carlo calculator (no external data).
"""

from __future__ import annotations

import asyncio
import functools
import json
import time
from pathlib import Path
from typing import Any, Dict

from dotenv import load_dotenv
from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse, JSONResponse
from pydantic import BaseModel, Field

from engine import PRESETS, run_parametric_simulation

load_dotenv()

_MICRO_ROOT = Path(__file__).resolve().parent
_DEBUG_LOG = Path(__file__).resolve().parent.parent / "debug-3f399f.log"


# #region agent log
def _agent_debug_log(payload: Dict[str, Any]) -> None:
    try:
        row = {
            **payload,
            "sessionId": "3f399f",
            "timestamp": int(time.time() * 1000),
        }
        with _DEBUG_LOG.open("a", encoding="utf-8") as f:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")
    except Exception:
        pass


# #endregion


class MaxBodySizeMiddleware:
    def __init__(self, app: Any, max_bytes: int = 5 * 1024 * 1024) -> None:
        self.app = app
        self.max_bytes = max_bytes

    async def __call__(self, scope: Any, receive: Any, send: Any) -> Any:
        if scope["type"] != "http" or scope["method"] in ("GET", "HEAD"):
            # #region agent log
            try:
                if scope["type"] == "http" and scope.get("path") == "/health":
                    _agent_debug_log(
                        {
                            "hypothesisId": "H4",
                            "location": "main.py:MaxBodySizeMiddleware",
                            "message": "GET /health entered outer middleware",
                            "data": {"method": scope.get("method"), "client": scope.get("client")},
                        }
                    )
            except Exception:
                pass
            # #endregion
            return await self.app(scope, receive, send)

        body_size = 0
        chunks: list[Any] = []

        async def replay_receive() -> Any:
            if chunks:
                return chunks.pop(0)
            return {"type": "http.request", "body": b"", "more_body": False}

        while True:
            message = await receive()
            if message["type"] != "http.request":
                chunks.append(message)
                continue

            body_size += len(message.get("body", b""))
            chunks.append(message)

            if body_size > self.max_bytes:
                response = JSONResponse(
                    {"detail": "Request body too large (5 MB max)."},
                    status_code=413,
                )
                await response(scope, receive, send)
                while message.get("more_body", False):
                    message = await receive()
                return

            if not message.get("more_body", False):
                break

        await self.app(scope, replay_receive, send)


app = FastAPI(title="Vela Parametric v1", version="1.0.0")

app.add_middleware(MaxBodySizeMiddleware)
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["POST", "GET", "OPTIONS"],
    allow_headers=["*"],
)


class SimulateRequest(BaseModel):
    starting_value: float = Field(ge=1000, le=50_000_000)
    annual_contribution: float = Field(default=0.0, ge=0, le=1_000_000)
    withdrawal_rate_pct: float = Field(default=0.0, ge=0, le=20)
    preset: str = Field(default="custom", max_length=20)
    annual_return_pct: float = Field(ge=0.0, le=30.0)
    annual_volatility_pct: float = Field(ge=0.0, le=60.0)
    annual_fee_pct: float = Field(default=0.0, ge=0.0, le=5.0)
    years: int = Field(ge=1, le=50)


def _normalise_preset(raw: str) -> str:
    return raw.strip().lower().replace(" ", "_").replace("-", "_")


@app.get("/health")
def health() -> Dict[str, str]:
    # #region agent log
    _agent_debug_log(
        {
            "hypothesisId": "H4",
            "location": "main.py:health",
            "message": "health handler executed",
            "data": {},
        }
    )
    # #endregion
    return {"status": "ok", "service": "vela-parametric-v1"}


def _serve_calculator() -> FileResponse:
    html = _MICRO_ROOT / "calculator.html"
    if not html.is_file():
        raise HTTPException(status_code=404, detail="calculator.html not found.")
    return FileResponse(html, headers={"Cache-Control": "no-store"})


@app.get("/")
def serve_root() -> FileResponse:
    return _serve_calculator()


@app.post("/api/v1/simulate")
async def simulate(req: SimulateRequest) -> Dict[str, Any]:
    pk = _normalise_preset(req.preset)
    allowed = {"custom", *PRESETS.keys()}
    if pk not in allowed:
        raise HTTPException(
            status_code=422,
            detail=f"Invalid preset {req.preset!r}. Use one of: custom, "
            + ", ".join(sorted(PRESETS.keys()))
            + ".",
        )

    annual_return = float(req.annual_return_pct)
    annual_vol = float(req.annual_volatility_pct)
    if pk != "custom":
        pr = PRESETS[pk]
        annual_return = float(pr["return_pct"])
        annual_vol = float(pr["volatility_pct"])

    fn = functools.partial(
        run_parametric_simulation,
        float(req.starting_value),
        float(req.annual_contribution),
        float(req.withdrawal_rate_pct),
        annual_return,
        annual_vol,
        float(req.annual_fee_pct),
        int(req.years),
        5000,
        preset_label=pk if pk != "custom" else "custom",
    )

    loop = asyncio.get_running_loop()
    try:
        result: Dict[str, Any] = await loop.run_in_executor(None, fn)
    except Exception as exc:
        raise HTTPException(status_code=500, detail=str(exc)) from exc

    return result


# #region agent log
@app.on_event("startup")
async def _debug_startup() -> None:
    paths = sorted({getattr(r, "path", "") for r in app.routes if getattr(r, "path", None)})
    _agent_debug_log(
        {
            "hypothesisId": "H1",
            "location": "main.py:startup",
            "message": "FastAPI startup complete",
            "data": {"registered_paths_sample": [p for p in paths if p][:12]},
        }
    )


# #endregion
