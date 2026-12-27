import httpx

from strava_recommender import strava_client


def test_power_stream_server_error_does_not_abort_activity_import(monkeypatch):
    activity_id = 15785239528
    activity = {
        "id": activity_id,
        "type": "Ride",
        "start_latlng": [42.0, -71.0],
        "distance": 25000.0,
        "total_elevation_gain": 100.0,
        "average_speed": 7.0,
        "start_date": "2024-06-01T10:00:00Z",
        "elapsed_time": 3600,
        "moving_time": 3500,
    }
    request = httpx.Request("GET", "https://www.strava.com/api/v3/athlete/activities")
    failures = []

    monkeypatch.setattr(strava_client, "_get_access_token", lambda user_id: "access-token")

    def get_activities(url, *, params, **kwargs):
        body = [activity] if params["page"] == 1 else []
        return httpx.Response(200, json=body, request=request)

    monkeypatch.setattr(strava_client.httpx, "get", get_activities)

    def fail_power_stream(activity_id, access_token):
        error_response = httpx.Response(
            500,
            request=httpx.Request(
                "GET",
                f"https://www.strava.com/api/v3/activities/{activity_id}/streams",
            ),
        )
        error_response.raise_for_status()

    monkeypatch.setattr(strava_client, "_fetch_activity_power_stream", fail_power_stream)

    activities = strava_client.fetch_cycling_activities(
        user_id=1234,
        on_stream_failure=lambda failed_id, status_code: failures.append(
            (failed_id, status_code)
        ),
    )

    assert [item.strava_id for item in activities] == [activity_id]
    assert failures == [(activity_id, 500)]
    assert activities[0].np_5m_watts is None


def test_virtual_ride_without_gps_is_imported_as_indoor(monkeypatch):
    activity = {
        "id": 2468,
        "type": "Ride",
        "sport_type": "VirtualRide",
        "trainer": True,
        "start_latlng": None,
        "distance": 18000.0,
        "total_elevation_gain": 0.0,
        "average_speed": 5.0,
        "start_date": "2024-06-02T10:00:00Z",
        "elapsed_time": 3600,
        "moving_time": 3500,
    }
    request = httpx.Request("GET", "https://www.strava.com/api/v3/athlete/activities")

    monkeypatch.setattr(strava_client, "_get_access_token", lambda user_id: "access-token")

    def get_activities(url, *, params, **kwargs):
        body = [activity] if params["page"] == 1 else []
        return httpx.Response(200, json=body, request=request)

    monkeypatch.setattr(strava_client.httpx, "get", get_activities)
    monkeypatch.setattr(strava_client, "_fetch_activity_power_stream", lambda *args: [])

    activities = strava_client.fetch_cycling_activities(user_id=1234)

    assert len(activities) == 1
    assert activities[0].indoor is True
    assert activities[0].start_lat is None
    assert activities[0].start_lon is None


def test_initial_sync_defaults_to_last_six_months(monkeypatch):
    from datetime import datetime, timedelta, timezone

    request = httpx.Request("GET", "https://www.strava.com/api/v3/athlete/activities")
    request_params = []
    now = datetime.now(timezone.utc)

    monkeypatch.setattr(strava_client, "_get_access_token", lambda user_id: "access-token")

    def get_activities(url, *, params, **kwargs):
        request_params.append(params)
        return httpx.Response(200, json=[], request=request)

    monkeypatch.setattr(strava_client.httpx, "get", get_activities)

    activities = strava_client.fetch_cycling_activities(user_id=1234)

    after = datetime.fromtimestamp(request_params[0]["after"], timezone.utc)
    assert activities == []
    assert now - timedelta(days=185) < after < now - timedelta(days=180)


def test_resync_requests_since_latest_activity_and_skips_known_power_streams(monkeypatch):
    from datetime import datetime, timedelta, timezone

    from strava_recommender.models.activity import EnrichedActivity

    existing_start = datetime.now(timezone.utc) - timedelta(days=10)
    existing_activity = EnrichedActivity(
        strava_id=1234,
        start_lat=42.0,
        start_lon=-71.0,
        distance_m=12000.0,
        elevation_gain_m=50.0,
        average_speed_mps=5.0,
        start_time=existing_start,
        elapsed_seconds=2400,
        moving_seconds=2300,
    )
    existing_data = {
        "id": 1234,
        "type": "Ride",
        "start_latlng": [42.0, -71.0],
        "distance": 12000.0,
        "total_elevation_gain": 50.0,
        "average_speed": 5.0,
        "start_date": existing_start.isoformat().replace("+00:00", "Z"),
        "elapsed_time": 2400,
        "moving_time": 2300,
    }
    new_data = {
        **existing_data,
        "id": 5678,
        "start_date": (existing_start + timedelta(days=1)).isoformat().replace("+00:00", "Z"),
    }
    request = httpx.Request("GET", "https://www.strava.com/api/v3/athlete/activities")
    request_params = []
    stream_ids = []

    monkeypatch.setattr(strava_client, "_get_access_token", lambda user_id: "access-token")

    def get_activities(url, *, params, **kwargs):
        request_params.append(params)
        body = [existing_data, new_data] if params["page"] == 1 else []
        return httpx.Response(200, json=body, request=request)

    monkeypatch.setattr(strava_client.httpx, "get", get_activities)
    monkeypatch.setattr(
        strava_client,
        "_fetch_activity_power_stream",
        lambda activity_id, access_token: stream_ids.append(activity_id) or [],
    )

    activities = strava_client.fetch_cycling_activities(
        user_id=1234,
        existing_activities=[existing_activity],
    )

    expected_after = int(existing_activity.start_time.timestamp()) - 7 * 24 * 60 * 60
    assert request_params[0]["after"] == expected_after
    assert [activity.strava_id for activity in activities] == [5678]
    assert stream_ids == [5678]

    request_params.clear()
    stream_ids.clear()
    strava_client.fetch_cycling_activities(
        user_id=1234,
        existing_activities=[existing_activity],
        history_range="all_time",
    )

    assert "after" not in request_params[0]
    assert stream_ids == [5678]
