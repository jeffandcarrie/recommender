from datetime import datetime, timezone
from urllib.parse import parse_qs, urlparse

import pytest
from fastapi.testclient import TestClient

from strava_recommender.api.app import create_app
from strava_recommender.config import get_settings
from strava_recommender.models.activity import EnrichedActivity
from strava_recommender.storage import (
    load_sync_status,
    load_tokens,
    save_activities,
    save_sync_status,
)


@pytest.mark.parametrize(
    ("method", "path"),
    [
        ("get", "/api/me"),
        ("get", "/api/activities"),
        ("get", "/api/routes"),
        ("get", "/api/stats/timeseries"),
        ("get", "/api/stats/headwind-scatter"),
        ("get", "/api/stats/performance-gains"),
        ("get", "/api/stats/weekly-performance-gains"),
        ("get", "/api/recommend"),
        ("get", "/api/sync"),
        ("post", "/api/sync"),
    ],
)
def test_api_requires_strava_session(method, path):
    client = TestClient(create_app())

    response = getattr(client, method)(path)

    assert response.status_code == 401


def _sign_in(client: TestClient, monkeypatch, athlete_id: int) -> None:
    from strava_recommender import strava_client

    monkeypatch.setattr(
        strava_client,
        "exchange_authorization_code",
        lambda code: {
            "athlete": {"id": athlete_id},
            "refresh_token": f"refresh-{athlete_id}",
            "expires_at": 123456,
            "scope": "read,activity:read_all",
        },
    )
    login_response = client.get("/auth/strava/login", follow_redirects=False)
    query = parse_qs(urlparse(login_response.headers["location"]).query)
    state = query["state"][0]

    callback_response = client.get(
        f"/auth/strava/callback?code=valid-code&state={state}&scope=read,activity:read_all",
        follow_redirects=False,
    )

    assert callback_response.status_code == 307
    assert client.get("/api/me").json() == {"athlete_id": athlete_id}


def _activity(strava_id: int) -> EnrichedActivity:
    return EnrichedActivity(
        strava_id=strava_id,
        start_lat=51.5,
        start_lon=-0.1,
        distance_m=25000.0,
        elevation_gain_m=100.0,
        average_speed_mps=7.0,
        start_time=datetime(2024, 6, 1, 10, 0, tzinfo=timezone.utc),
        elapsed_seconds=3600,
        moving_seconds=3500,
    )


def test_session_reads_only_authenticated_athlete_data(tmp_data_dir, monkeypatch):
    save_activities([_activity(101)], user_id=1001)
    save_activities([_activity(202)], user_id=2002)
    client = TestClient(create_app())
    _sign_in(client, monkeypatch, athlete_id=1001)

    response = client.get("/api/activities")

    assert response.status_code == 200
    assert [activity["strava_id"] for activity in response.json()] == [101]
    assert load_tokens(user_id=1001)["refresh_token"] == "refresh-1001"


def test_stale_sync_status_is_marked_interrupted(tmp_data_dir, monkeypatch):
    client = TestClient(create_app())
    _sign_in(client, monkeypatch, athlete_id=1001)
    save_sync_status({"status": "running", "stage": "fetching"}, user_id=1001)

    response = client.get("/api/sync")

    assert response.json()["status"] == "failed"
    assert response.json()["stage"] == "interrupted"


def test_start_sync_preserves_history_scan_marker(tmp_data_dir, monkeypatch):
    from strava_recommender import sync_service

    client = TestClient(create_app())
    _sign_in(client, monkeypatch, athlete_id=1001)
    save_sync_status({"activity_history_scan_complete": True}, user_id=1001)
    observed_markers = []

    def fake_sync(user_id, progress=None):
        observed_markers.append(
            load_sync_status(user_id=user_id).get("activity_history_scan_complete")
        )
        return {
            "activities": 0,
            "new_activities": 0,
            "routes": 0,
            "weather_failures": 0,
            "stream_failures": 0,
            "model_trained": False,
        }

    monkeypatch.setattr(sync_service, "sync_user_data", fake_sync)

    response = client.post("/api/sync")

    assert response.status_code == 202
    assert observed_markers == [True]
    assert load_sync_status(user_id=1001)["activity_history_scan_complete"] is True


def test_strava_oauth_rejects_invalid_state(monkeypatch):
    client = TestClient(create_app())
    login_response = client.get("/auth/strava/login", follow_redirects=False)
    query = parse_qs(urlparse(login_response.headers["location"]).query)
    state = query["state"][0]

    response = client.get(
        f"/auth/strava/callback?code=valid-code&state={state}-tampered",
        follow_redirects=False,
    )

    assert response.status_code == 400


def test_app_rejects_short_session_secret(monkeypatch):
    monkeypatch.setenv("SESSION_SECRET", "not-a-secure-secret")
    get_settings.cache_clear()

    with pytest.raises(RuntimeError, match="at least 32 characters"):
        create_app()

    get_settings.cache_clear()
