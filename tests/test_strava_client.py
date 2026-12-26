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
