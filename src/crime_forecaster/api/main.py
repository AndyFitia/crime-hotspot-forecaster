"""FastAPI application entrypoint with CORS, latency instrumentation, and error mapping."""

from __future__ import annotations

import time
from collections.abc import Awaitable, Callable

from fastapi import FastAPI, Request, Response
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse

from crime_forecaster import __version__
from crime_forecaster.api.routes import cities, explain, forecast, health, monitoring
from crime_forecaster.core.config import get_settings
from crime_forecaster.core.exceptions import CityNotFoundError, ModelNotFoundError
from crime_forecaster.core.logging import configure_logging


def create_app() -> FastAPI:
    settings = get_settings()
    configure_logging(settings.log_level)

    app = FastAPI(
        title="Crime Hotspot Forecaster API",
        description=(
            "Country-agnostic spatiotemporal crime hotspot forecasting API with "
            "ICAI 2026 XAI Trust Certification and Evidently AI drift monitoring. "
            "Predicts area-level reported incident counts only, never individuals."
        ),
        version=__version__,
    )

    app.add_middleware(
        CORSMiddleware,
        allow_origins=settings.cors_origin_list,
        allow_credentials=True,
        allow_methods=["*"],
        allow_headers=["*"],
    )

    @app.middleware("http")
    async def add_latency_header(
        request: Request,
        call_next: Callable[[Request], Awaitable[Response]],
    ) -> Response:
        start = time.perf_counter()
        response = await call_next(request)
        elapsed_ms = (time.perf_counter() - start) * 1000.0
        response.headers["X-Process-Time-Ms"] = f"{elapsed_ms:.2f}"
        return response

    @app.exception_handler(CityNotFoundError)
    async def city_not_found_handler(_request: Request, exc: CityNotFoundError) -> JSONResponse:
        return JSONResponse(status_code=404, content={"detail": str(exc)})

    @app.exception_handler(ModelNotFoundError)
    async def model_not_found_handler(_request: Request, exc: ModelNotFoundError) -> JSONResponse:
        return JSONResponse(status_code=503, content={"detail": str(exc)})

    @app.get("/", tags=["root"])
    def root() -> dict[str, str]:
        return {
            "service": "crime-hotspot-forecaster",
            "version": __version__,
            "docs": "/docs",
            "health": "/health",
        }

    app.include_router(health.router)
    app.include_router(cities.router)
    app.include_router(forecast.router)
    app.include_router(explain.router)
    app.include_router(monitoring.router)
    return app


app = create_app()
