from strava_recommender.storage import load_activities, load_routes, save_activities
from strava_recommender.sync_service import sync_user_data


def test_first_sync_skips_weather_enrichment(tmp_data_dir, sample_activities, monkeypatch):
    from strava_recommender import sync_service

    progress_events = []
    initial_activity = sample_activities[0].model_copy(
        update={"weather_condition": "", "temp_c": 0.0}
    )

    def unexpected_weather(*args, **kwargs):
        raise AssertionError("First sync must not request historical weather")

    monkeypatch.setattr(
        sync_service,
        "fetch_cycling_activities",
        lambda user_id, **kwargs: [initial_activity],
    )
    monkeypatch.setattr(sync_service, "get_historical_weather", unexpected_weather)
    monkeypatch.setattr(
        sync_service,
        "cluster_activities",
        lambda activities: (activities, []),
    )
    monkeypatch.setattr(sync_service, "geocode_routes", lambda routes: None)

    result = sync_user_data(
        user_id=9003,
        progress=lambda stage, current, total, message, latest_activity: progress_events.append(
            (stage, message)
        ),
    )

    assert result["activities"] == 1
    assert result["weather_failures"] == 0
    assert any(
        stage == "enriching_weather" and "Skipping weather" in message
        for stage, message in progress_events
    )

    monkeypatch.setattr(
        sync_service,
        "get_historical_weather",
        lambda lat, lon, timestamp, user_id: {
            "temp_c": 18.0,
            "weather_condition": "Clear",
        },
    )
    later_result = sync_user_data(user_id=9003)

    assert later_result["new_activities"] == 0
    assert load_activities(user_id=9003)[0].weather_condition == "Clear"


def test_sync_processes_and_saves_only_for_target_user(
    tmp_data_dir, sample_activities, monkeypatch
):
    from strava_recommender import sync_service

    progress_events = []
    weather_calls = []
    save_activities(sample_activities[:1], user_id=9001)

    def fetch_activities(user_id, *, on_activity=None, on_stream_failure=None):
        if on_activity:
            on_activity(len(sample_activities), sample_activities[-1])
        if on_stream_failure:
            on_stream_failure(sample_activities[0].strava_id, 500)
        return sample_activities

    monkeypatch.setattr(sync_service, "fetch_cycling_activities", fetch_activities)

    def get_weather(lat, lon, timestamp, user_id):
        weather_calls.append((lat, lon, timestamp, user_id))
        return {
            "temp_c": 18.0,
            "weather_condition": "Clear",
        }

    monkeypatch.setattr(sync_service, "get_historical_weather", get_weather)
    monkeypatch.setattr(sync_service, "geocode_routes", lambda routes: None)
    monkeypatch.setattr(
        sync_service,
        "train",
        lambda feature_matrix, user_id: {"sample_count": len(feature_matrix)},
    )

    result = sync_user_data(
        user_id=9001,
        progress=lambda stage, current, total, message, latest_activity: progress_events.append(
            (stage, current, total, message, latest_activity)
        ),
    )

    assert result["activities"] == len(sample_activities)
    assert result["routes"] > 0
    assert result["stream_failures"] == 1
    assert result["model_trained"] is True
    assert len(weather_calls) == len(sample_activities) - 1
    assert {event[0] for event in progress_events} >= {
        "fetching",
        "enriching_weather",
        "clustering",
        "training",
    }
    latest_ride = next(event[4] for event in progress_events if event[4] is not None)
    assert latest_ride["distance_km"] == sample_activities[-1].distance_m / 1000
    assert len(load_activities(user_id=9001)) == len(sample_activities)
    assert load_activities(user_id=9002) == []
    assert load_routes(user_id=9001)
    assert load_routes(user_id=9002) == []
