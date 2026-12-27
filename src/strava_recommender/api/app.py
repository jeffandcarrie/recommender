import logging
import math
import secrets
from datetime import datetime, timezone
from pathlib import Path
from threading import Lock
from typing import Literal
from urllib.parse import urlencode, urlsplit

from fastapi import (
    BackgroundTasks,
    Depends,
    FastAPI,
    HTTPException,
    Query,
    Request,
    Response,
)
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse, RedirectResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel
from starlette.middleware.sessions import SessionMiddleware

from strava_recommender.analysis import GainMetric, build_performance_gains, build_weekly_performance_gains
from strava_recommender.config import get_settings
from strava_recommender.geo import bearing_to_compass
from strava_recommender.models.activity import EnrichedActivity
from strava_recommender.storage import (
    load_activities,
    load_routes,
    load_sync_status,
    save_sync_status,
    save_tokens,
)
from strava_recommender.weather_client import get_current_weather

logger = logging.getLogger(__name__)
STRAVA_AUTH_URL = "https://www.strava.com/oauth/authorize"


Metric = Literal[
    "average_watts",
    "weighted_average_watts",
    "average_speed_kmh",
    "distance_km",
    "elevation_gain_m",
    "moving_minutes",
]


class ActivityOut(BaseModel):
    strava_id: int
    start_time: str
    distance_km: float
    elevation_gain_m: float
    average_speed_kmh: float
    average_watts: float | None
    weighted_average_watts: float | None
    np_20m_watts: float | None
    np_5m_watts: float | None
    moving_minutes: float
    temp_c: float
    wind_speed_mps: float
    wind_deg: int
    weather_condition: str
    bearing_deg: float | None
    headwind_mps: float | None
    route_id: int | None


class TimeseriesPoint(BaseModel):
    date: str
    value: float
    count: int


class HeadwindPoint(BaseModel):
    strava_id: int
    headwind_mps: float
    average_speed_kmh: float
    average_watts: float | None
    distance_km: float


class RouteWeather(BaseModel):
    temp_c: float
    wind_speed_mps: float
    wind_deg: int
    weather_condition: str
    wind_alignment: float | None
    direction: str | None


class RouteOut(BaseModel):
    route_id: int
    centroid_lat: float
    centroid_lon: float
    activity_count: int
    avg_distance_m: float
    avg_elevation_gain_m: float
    avg_elevation_per_km: float
    avg_bearing_deg: float | None
    label: str | None
    location_name: str | None
    weather: RouteWeather | None = None


class PerformanceGain(BaseModel):
    route_id: int
    label: str | None
    location_name: str | None
    strava_id: int
    start_time: str
    metric: GainMetric
    metric_unit: str
    current_value: float
    baseline_value: float
    improvement_value: float
    current_power_watts: float | None
    baseline_power_watts: float | None
    improvement_watts: float | None
    power_metric: str
    distance_km: float
    elevation_gain_m: float
    weighted_average_watts: float | None
    weather_condition: str
    temp_c: float


class WeeklyPerformanceGain(BaseModel):
    week: str
    week_start: str
    route_names: list[str]
    ride_count: int
    metric: GainMetric
    metric_unit: str
    total_improvement: float
    avg_improvement: float
    peak_improvement: float
    total_improvement_watts: float | None
    total_distance_km: float
    total_elevation_m: float
    avg_power_watts: float
    hard_session_count: int
    previous_week_label: str | None
    previous_week_ride_count: int
    previous_week_hard_sessions: int
    previous_week_total_distance_km: float
    previous_week_avg_power_watts: float
    key_driver: str
    training_summary: str


def _headwind(activity: EnrichedActivity) -> float | None:
    if activity.bearing_deg is None or not activity.weather_condition:
        return None
    wind_rad = math.radians(activity.wind_deg)
    bearing_rad = math.radians(activity.bearing_deg)
    alignment = math.cos(wind_rad - bearing_rad)
    return activity.wind_speed_mps * (-alignment)


def _to_out(a: EnrichedActivity) -> ActivityOut:
    return ActivityOut(
        strava_id=a.strava_id,
        start_time=a.start_time.isoformat(),
        distance_km=a.distance_m / 1000,
        elevation_gain_m=a.elevation_gain_m,
        average_speed_kmh=a.average_speed_mps * 3.6,
        average_watts=a.average_watts,
        weighted_average_watts=a.weighted_average_watts,
        np_20m_watts=a.np_20m_watts,
        np_5m_watts=a.np_5m_watts,
        moving_minutes=a.moving_seconds / 60,
        temp_c=a.temp_c,
        wind_speed_mps=a.wind_speed_mps,
        wind_deg=a.wind_deg,
        weather_condition=a.weather_condition,
        bearing_deg=a.bearing_deg,
        headwind_mps=_headwind(a),
        route_id=a.route_id,
    )


def _metric_value(a: EnrichedActivity, metric: Metric) -> float | None:
    if metric == "average_watts":
        return a.average_watts
    if metric == "weighted_average_watts":
        return a.weighted_average_watts
    if metric == "average_speed_kmh":
        return a.average_speed_mps * 3.6
    if metric == "distance_km":
        return a.distance_m / 1000
    if metric == "elevation_gain_m":
        return a.elevation_gain_m
    if metric == "moving_minutes":
        return a.moving_seconds / 60
    return None


def create_app() -> FastAPI:
    settings = get_settings()
    if len(settings.session_secret) < 32:
        raise RuntimeError("SESSION_SECRET must be a random value of at least 32 characters")
    public_url = settings.public_base_url.rstrip("/")
    parsed_public_url = urlsplit(public_url)
    if parsed_public_url.scheme not in {"http", "https"} or not parsed_public_url.netloc:
        raise RuntimeError("PUBLIC_BASE_URL must be an absolute http:// or https:// URL")
    if (
        parsed_public_url.path not in {"", "/"}
        or parsed_public_url.query
        or parsed_public_url.fragment
        or parsed_public_url.username
        or parsed_public_url.password
    ):
        raise RuntimeError("PUBLIC_BASE_URL must contain only the app's origin")
    if parsed_public_url.scheme != "https" and parsed_public_url.hostname not in {
        "localhost",
        "127.0.0.1",
        "::1",
    }:
        raise RuntimeError("PUBLIC_BASE_URL must use HTTPS except for localhost development")

    app = FastAPI(title="Strava Recommender")
    app.add_middleware(
        SessionMiddleware,
        secret_key=settings.session_secret,
        session_cookie="strava_session",
        max_age=14 * 24 * 60 * 60,
        same_site="lax",
        https_only=parsed_public_url.scheme == "https",
    )

    # CORS for vite dev server (5173)
    app.add_middleware(
        CORSMiddleware,
        allow_origins=["http://localhost:5173"],
        allow_methods=["*"],
        allow_headers=["*"],
    )

    active_syncs: set[int] = set()
    sync_lock = Lock()

    def authenticated_athlete(request: Request) -> int:
        athlete_id = request.session.get("athlete_id")
        if not isinstance(athlete_id, int) or athlete_id <= 0:
            raise HTTPException(status_code=401, detail="Sign in with Strava to continue")
        return athlete_id

    @app.get("/auth/strava/login")
    def strava_login(request: Request) -> RedirectResponse:
        state = secrets.token_urlsafe(32)
        request.session["strava_oauth_state"] = state
        redirect_uri = f"{public_url}/auth/strava/callback"
        query = urlencode(
            {
                "client_id": settings.strava_client_id,
                "redirect_uri": redirect_uri,
                "response_type": "code",
                "approval_prompt": "auto",
                "scope": "read,activity:read_all",
                "state": state,
            }
        )
        return RedirectResponse(f"{STRAVA_AUTH_URL}?{query}")

    @app.get("/auth/strava/callback")
    def strava_callback(
        request: Request,
        code: str | None = None,
        state: str | None = None,
        scope: str | None = None,
        error: str | None = None,
    ) -> RedirectResponse:
        expected_state = request.session.pop("strava_oauth_state", None)
        if not state or not expected_state or not secrets.compare_digest(state, expected_state):
            raise HTTPException(status_code=400, detail="Invalid Strava OAuth state")
        if error:
            return RedirectResponse(f"{public_url}/?auth_error=denied")
        if not code:
            raise HTTPException(
                status_code=400,
                detail="Strava did not return an authorization code",
            )

        from strava_recommender.strava_client import exchange_authorization_code

        token_data = exchange_authorization_code(code)
        athlete = token_data.get("athlete")
        athlete_id = athlete.get("id") if isinstance(athlete, dict) else None
        refresh_token = token_data.get("refresh_token")
        if not isinstance(athlete_id, int) or athlete_id <= 0 or not refresh_token:
            raise HTTPException(
                status_code=502,
                detail="Strava authorization response did not include athlete identity and tokens",
            )
        scopes = set((scope or "").split(","))
        if "activity:read_all" not in scopes:
            raise HTTPException(
                status_code=403,
                detail="Authorize access to private activities to use the recommender",
            )

        save_tokens(
            {
                "refresh_token": refresh_token,
                "expires_at": token_data.get("expires_at"),
            },
            user_id=athlete_id,
        )
        request.session.clear()
        request.session["athlete_id"] = athlete_id
        return RedirectResponse(public_url)

    @app.post("/auth/logout", status_code=204)
    def logout(request: Request) -> Response:
        request.session.clear()
        return Response(status_code=204)

    @app.get("/api/me")
    def get_current_user(
        athlete_id: int = Depends(authenticated_athlete),
    ) -> dict[str, int]:
        return {"athlete_id": athlete_id}

    def run_user_sync(
        athlete_id: int,
        history_range: Literal["six_months", "all_time"],
    ) -> None:
        def report_progress(
            stage: str,
            current: int | None,
            total: int | None,
            message: str,
            latest_activity: dict[str, str | float | None] | None,
        ) -> None:
            status = {
                **load_sync_status(user_id=athlete_id),
                "status": "running",
                "stage": stage,
                "current": current,
                "total": total,
                "message": message,
            }
            if latest_activity is not None:
                status["latest_activity"] = latest_activity
            save_sync_status(status, user_id=athlete_id)

        try:
            from strava_recommender.sync_service import sync_user_data

            result = sync_user_data(
                athlete_id,
                progress=report_progress,
                history_range=history_range,
            )
        except Exception as exc:
            logger.exception("Strava sync failed for athlete %s", athlete_id)
            status = load_sync_status(user_id=athlete_id)
            status.update(
                {
                    "status": "failed",
                    "error": str(exc),
                    "message": "Sync failed.",
                    "completed_at": datetime.now(timezone.utc).isoformat(),
                }
            )
            save_sync_status(status, user_id=athlete_id)
        else:
            status = load_sync_status(user_id=athlete_id)
            status.update(
                {
                    "status": "completed",
                    "stage": "completed",
                    "current": None,
                    "total": None,
                    "message": "Sync completed.",
                    **result,
                    "completed_at": datetime.now(timezone.utc).isoformat(),
                }
            )
            save_sync_status(status, user_id=athlete_id)
        finally:
            with sync_lock:
                active_syncs.discard(athlete_id)

    @app.post("/api/sync", status_code=202)
    def start_sync(
        background_tasks: BackgroundTasks,
        athlete_id: int = Depends(authenticated_athlete),
        history_range: Literal["six_months", "all_time"] = Query("six_months"),
    ) -> dict[str, str]:
        with sync_lock:
            if athlete_id in active_syncs:
                raise HTTPException(status_code=409, detail="A Strava sync is already running")
            save_sync_status(
                {
                    "status": "running",
                    "stage": "starting",
                    "current": None,
                    "total": None,
                    "message": "Starting sync…",
                    "history_range": history_range,
                    "started_at": datetime.now(timezone.utc).isoformat(),
                },
                user_id=athlete_id,
            )
            active_syncs.add(athlete_id)
        background_tasks.add_task(run_user_sync, athlete_id, history_range)
        return {"status": "running"}

    @app.get("/api/sync")
    def get_sync_status(
        athlete_id: int = Depends(authenticated_athlete),
    ) -> dict:
        status = load_sync_status(user_id=athlete_id)
        with sync_lock:
            is_active = athlete_id in active_syncs
        if status.get("status") == "running" and not is_active:
            status.update(
                {
                    "status": "failed",
                    "stage": "interrupted",
                    "error": "The previous sync stopped before completing. Start another sync to retry.",
                    "message": "Previous sync was interrupted.",
                    "completed_at": datetime.now(timezone.utc).isoformat(),
                }
            )
            save_sync_status(status, user_id=athlete_id)
        return status

    @app.get("/api/activities", response_model=list[ActivityOut])
    def get_activities(
        athlete_id: int = Depends(authenticated_athlete),
    ) -> list[ActivityOut]:
        activities = load_activities(user_id=athlete_id)
        activities.sort(key=lambda a: a.start_time)
        return [_to_out(a) for a in activities]

    @app.get("/api/routes", response_model=list[RouteOut])
    def get_routes(
        with_weather: bool = False,
        athlete_id: int = Depends(authenticated_athlete),
    ) -> list[RouteOut]:
        routes = load_routes(user_id=athlete_id)
        if not with_weather:
            return [RouteOut(**r.model_dump()) for r in routes]

        # Dedupe weather lookups by rounded centroid; the client cache also handles repeats.
        weather_by_key: dict[str, dict] = {}
        out: list[RouteOut] = []
        for r in routes:
            key = f"{round(r.centroid_lat, 2)},{round(r.centroid_lon, 2)}"
            if key not in weather_by_key:
                try:
                    weather_by_key[key] = get_current_weather(r.centroid_lat, r.centroid_lon)
                except Exception:
                    weather_by_key[key] = {}
            w = weather_by_key[key]
            rw: RouteWeather | None = None
            if w:
                wind_alignment: float | None = None
                direction: str | None = None
                if r.avg_bearing_deg is not None:
                    wind_rad = math.radians(w.get("wind_deg", 0))
                    bearing_rad = math.radians(r.avg_bearing_deg)
                    wind_alignment = math.cos(wind_rad - bearing_rad)
                    direction = bearing_to_compass(r.avg_bearing_deg)
                rw = RouteWeather(
                    temp_c=w.get("temp_c", 0.0),
                    wind_speed_mps=w.get("wind_speed_mps", 0.0),
                    wind_deg=int(w.get("wind_deg", 0)),
                    weather_condition=w.get("weather_condition", ""),
                    wind_alignment=wind_alignment,
                    direction=direction,
                )
            out.append(RouteOut(**r.model_dump(), weather=rw))
        return out

    @app.get("/api/stats/timeseries", response_model=list[TimeseriesPoint])
    def get_timeseries(
        metric: Metric = Query("average_watts"),
        bucket: Literal["month", "week"] = Query("month"),
        athlete_id: int = Depends(authenticated_athlete),
    ) -> list[TimeseriesPoint]:
        activities = load_activities(user_id=athlete_id)
        buckets: dict[str, list[float]] = {}
        for a in activities:
            value = _metric_value(a, metric)
            if value is None:
                continue
            if bucket == "month":
                key = a.start_time.strftime("%Y-%m")
            else:
                iso = a.start_time.isocalendar()
                key = f"{iso.year}-W{iso.week:02d}"
            buckets.setdefault(key, []).append(value)

        def _aggregate(values: list[float]) -> float:
            if metric in {"distance_km", "elevation_gain_m", "moving_minutes"}:
                return sum(values)
            return sum(values) / len(values)

        return [
            TimeseriesPoint(date=k, value=_aggregate(v), count=len(v))
            for k, v in sorted(buckets.items())
        ]

    @app.get("/api/stats/headwind-scatter", response_model=list[HeadwindPoint])
    def get_headwind_scatter(
        athlete_id: int = Depends(authenticated_athlete),
    ) -> list[HeadwindPoint]:
        points: list[HeadwindPoint] = []
        for a in load_activities(user_id=athlete_id):
            hw = _headwind(a)
            if hw is None:
                continue
            points.append(
                HeadwindPoint(
                    strava_id=a.strava_id,
                    headwind_mps=hw,
                    average_speed_kmh=a.average_speed_mps * 3.6,
                    average_watts=a.average_watts,
                    distance_km=a.distance_m / 1000,
                )
            )
        return points

    @app.get("/api/stats/performance-gains", response_model=list[PerformanceGain])
    def get_performance_gains(
        metric: GainMetric = "total_kj",
        athlete_id: int = Depends(authenticated_athlete),
    ) -> list[PerformanceGain]:
        activities = load_activities(user_id=athlete_id)
        routes = load_routes(user_id=athlete_id)
        rows = build_performance_gains(activities, routes, metric=metric)
        return [PerformanceGain(**row) for row in rows]

    @app.get("/api/stats/weekly-performance-gains", response_model=list[WeeklyPerformanceGain])
    def get_weekly_performance_gains(
        metric: GainMetric = "total_kj",
        athlete_id: int = Depends(authenticated_athlete),
    ) -> list[WeeklyPerformanceGain]:
        activities = load_activities(user_id=athlete_id)
        routes = load_routes(user_id=athlete_id)
        rows = build_weekly_performance_gains(activities, routes, metric=metric)
        return [WeeklyPerformanceGain(**row) for row in rows]

    @app.get("/api/recommend")
    def get_recommend(
        top_n: int = 3,
        time_available_minutes: float | None = None,
        athlete_id: int = Depends(authenticated_athlete),
    ) -> list[dict]:
        try:
            from strava_recommender.recommender import recommend
        except Exception as e:
            raise HTTPException(status_code=500, detail=str(e))

        try:
            results = recommend(
                top_n=top_n,
                time_available_minutes=time_available_minutes,
                user_id=athlete_id,
            )
        except FileNotFoundError as e:
            raise HTTPException(
                status_code=409,
                detail="No trained recommendation model yet. Sync your Strava activities first.",
            ) from e
        out = []
        for r in results:
            route = r["route"]
            activities = r.get("activities", [])
            sample_activities = sorted(
                activities, key=lambda a: a.start_time, reverse=True
            )[:5]
            out.append(
                {
                    "route_id": route.route_id,
                    "label": route.label,
                    "location_name": route.location_name,
                    "avg_distance_km": route.avg_distance_m / 1000,
                    "avg_elevation_gain_m": route.avg_elevation_gain_m,
                    "predicted_speed_kmh": r["predicted_speed_kmh"],
                    "estimated_time_minutes": r["estimated_time_minutes"],
                    "direction": r.get("direction"),
                    "wind_alignment": r.get("wind_alignment"),
                    "weather": r.get("weather"),
                    "sample_activities": [
                        {
                            "strava_id": a.strava_id,
                            "start_time": a.start_time.isoformat(),
                            "distance_km": a.distance_m / 1000,
                            "average_speed_kmh": a.average_speed_mps * 3.6,
                        }
                        for a in sample_activities
                    ],
                }
            )
        return out

    # Serve the built React bundle if it exists. Vite builds to web/dist.
    web_dist = Path(__file__).resolve().parents[3] / "web" / "dist"
    if web_dist.exists():
        app.mount(
            "/assets",
            StaticFiles(directory=web_dist / "assets"),
            name="assets",
        )

        @app.get("/")
        def index() -> FileResponse:
            return FileResponse(web_dist / "index.html")

        @app.get("/{full_path:path}")
        def spa_fallback(full_path: str) -> FileResponse:
            # Anything not matching /api/* falls back to index.html for SPA routing
            if full_path.startswith("api/"):
                raise HTTPException(status_code=404)
            target = web_dist / full_path
            if target.is_file():
                return FileResponse(target)
            return FileResponse(web_dist / "index.html")

    return app


app = create_app()
