import logging
from collections.abc import Callable
from datetime import datetime, timezone
from typing import Literal

import httpx

from strava_recommender.clustering import cluster_activities
from strava_recommender.feature_engineering import build_feature_matrix
from strava_recommender.geo import geocode_routes, temp_stress
from strava_recommender.models.activity import EnrichedActivity
from strava_recommender.predictor import train
from strava_recommender.storage import (
    load_activities,
    save_activities,
    save_routes,
)
from strava_recommender.strava_client import (
    _subtract_calendar_months,
    fetch_cycling_activities,
)
from strava_recommender.weather_client import get_historical_weather

logger = logging.getLogger(__name__)

ProgressReporter = Callable[
    [str, int | None, int | None, str, dict[str, str | float | None] | None],
    None,
]


def _activity_start_utc(activity: EnrichedActivity) -> datetime:
    if activity.start_time.tzinfo is None:
        return activity.start_time.replace(tzinfo=timezone.utc)
    return activity.start_time.astimezone(timezone.utc)


def sync_user_data(
    user_id: int,
    progress: ProgressReporter | None = None,
    history_range: Literal["six_months", "all_time"] = "six_months",
) -> dict[str, int | bool]:
    """Fetch, enrich, cluster, and train from one user's Strava activities."""
    def report(
        stage: str,
        current: int | None,
        total: int | None,
        message: str,
        latest_activity: dict[str, str | float | None] | None = None,
    ) -> None:
        if progress:
            if stream_failures and stage != "fetching":
                message += f" ({stream_failures} power stream lookup(s) failed)"
            progress(stage, current, total, message, latest_activity)

    latest_seen: EnrichedActivity | None = None
    latest_data: dict[str, str | float | None] | None = None
    fetched_count = 0
    stream_failures = 0

    def report_fetched_activity(count: int, activity: EnrichedActivity) -> None:
        nonlocal fetched_count, latest_data, latest_seen
        fetched_count = count
        if latest_seen is None or activity.start_time > latest_seen.start_time:
            latest_seen = activity
        latest_data = {
            "start_time": latest_seen.start_time.isoformat(),
            "distance_km": latest_seen.distance_m / 1000,
            "average_speed_kmh": latest_seen.average_speed_mps * 3.6,
            "average_watts": latest_seen.average_watts,
        }
        report(
            "fetching",
            count,
            None,
            f"Fetched {count} rides so far…"
            + (
                f" Power data unavailable for {stream_failures} ride(s)."
                if stream_failures
                else ""
            ),
            latest_data,
        )

    def report_stream_failure(activity_id: int, status_code: int) -> None:
        nonlocal stream_failures
        stream_failures += 1
        logger.warning(
            "Power stream lookup failed for activity %s with HTTP %s",
            activity_id,
            status_code,
        )
        report(
            "fetching",
            fetched_count,
            None,
            f"Fetched {fetched_count} rides; power data unavailable for "
            f"{stream_failures} ride(s) so far (last error HTTP {status_code}).",
            latest_data,
        )

    existing = load_activities(user_id=user_id)
    range_description = (
        "all-time history" if history_range == "all_time" else "the last 6 months"
    )
    report(
        "fetching",
        0,
        None,
        f"Checking Strava for rides in {range_description}…"
        if existing
        else f"Fetching rides from Strava for {range_description}…",
    )
    new_activities = fetch_cycling_activities(
        user_id,
        existing_activities=existing,
        history_range=history_range,
        on_activity=report_fetched_activity,
        on_stream_failure=report_stream_failure,
    )
    existing_ids = {activity.strava_id for activity in existing}
    to_enrich = [
        activity for activity in new_activities if activity.strava_id not in existing_ids
    ]
    weather_candidates = to_enrich
    if history_range == "six_months":
        weather_cutoff = _subtract_calendar_months(datetime.now(timezone.utc), 6)
        weather_candidates = [
            activity
            for activity in existing
            if _activity_start_utc(activity) >= weather_cutoff
        ] + to_enrich
    weather_targets = [
        activity
        for activity in weather_candidates
        if not activity.indoor
        and activity.start_lat is not None
        and activity.start_lon is not None
    ]

    weather_failures = 0
    if existing and weather_targets:
        report(
            "enriching_weather",
            0,
            len(weather_targets),
            f"Enriching weather for {len(weather_targets)} rides in the sync range…",
        )
        for index, activity in enumerate(weather_targets, 1):
            report(
                "enriching_weather",
                index,
                len(weather_targets),
                f"Enriching weather for ride {index} of {len(weather_targets)}…",
            )
            unix_timestamp = int(_activity_start_utc(activity).timestamp())
            try:
                weather = get_historical_weather(
                    activity.start_lat,
                    activity.start_lon,
                    unix_timestamp,
                    user_id=user_id,
                )
            except httpx.HTTPError:
                weather_failures += 1
                logger.exception(
                    "Historical weather lookup failed for Strava activity %s",
                    activity.strava_id,
                )
                continue
            for key, value in weather.items():
                setattr(activity, key, value)
            activity.temp_stress = temp_stress(activity.temp_c)
    elif existing:
        report(
            "enriching_weather",
            0,
            0,
            "No new outdoor rides need weather enrichment.",
        )
    else:
        report(
            "enriching_weather",
            0,
            len(weather_targets),
            "Skipping weather enrichment on your first sync to speed up the import.",
        )

    activities = existing + to_enrich
    report("clustering", None, None, f"Finding routes in {len(activities)} rides…")
    updated_activities, routes = cluster_activities(activities)
    geocode_routes(routes)
    save_activities(updated_activities, user_id=user_id)
    save_routes(routes, user_id=user_id)

    feature_matrix = build_feature_matrix(updated_activities, routes)
    model_trained = not feature_matrix.empty
    if model_trained:
        report("training", None, None, "Training your recommendation model…")
        train(feature_matrix, user_id=user_id)

    return {
        "activities": len(updated_activities),
        "new_activities": len(to_enrich),
        "routes": len(routes),
        "weather_failures": weather_failures,
        "stream_failures": stream_failures,
        "model_trained": model_trained,
    }
