from datetime import datetime, timedelta, timezone

from strava_recommender.analysis import (
    build_performance_gains,
    build_weekly_performance_gains,
    calculate_normalized_power,
)
from strava_recommender.models.activity import EnrichedActivity


class TestPerformanceGains:
    def test_weekly_rollup_counts_indoor_rides_without_route(self):
        indoor_activity = EnrichedActivity(
            strava_id=99,
            distance_m=18000,
            elevation_gain_m=0,
            average_speed_mps=5.0,
            average_watts=180,
            start_time=datetime(2024, 1, 2, tzinfo=timezone.utc),
            elapsed_seconds=3600,
            moving_seconds=3500,
            indoor=True,
        )

        weeks = build_weekly_performance_gains([indoor_activity])

        assert len(weeks) == 1
        assert weeks[0]["ride_count"] == 1
        assert weeks[0]["total_distance_km"] == 18.0
        assert weeks[0]["avg_power_watts"] == 180.0
        assert weeks[0]["route_names"] == []

    def test_calculate_normalized_power(self):
        np_value = calculate_normalized_power([100] * 300, 5 * 60)
        assert np_value == 100.0

    def test_build_performance_gains_ranks_improvement(self):
        activities = [
            EnrichedActivity(
                strava_id=1,
                start_lat=42.0,
                start_lon=-71.0,
                distance_m=5000,
                elevation_gain_m=100,
                average_speed_mps=5.0,
                np_20m_watts=180,
                start_time=datetime(2024, 1, 1, tzinfo=timezone.utc),
                elapsed_seconds=1800,
                moving_seconds=1800,
                route_id=10,
            ),
            EnrichedActivity(
                strava_id=2,
                start_lat=42.0,
                start_lon=-71.0,
                distance_m=5000,
                elevation_gain_m=100,
                average_speed_mps=6.0,
                np_20m_watts=220,
                start_time=datetime(2024, 1, 8, tzinfo=timezone.utc),
                elapsed_seconds=1800,
                moving_seconds=1800,
                route_id=10,
            ),
            EnrichedActivity(
                strava_id=3,
                start_lat=42.0,
                start_lon=-71.0,
                distance_m=5000,
                elevation_gain_m=100,
                average_speed_mps=7.0,
                np_20m_watts=260,
                start_time=datetime(2024, 1, 15, tzinfo=timezone.utc),
                elapsed_seconds=1800,
                moving_seconds=1800,
                route_id=10,
            ),
        ]

        gains = build_performance_gains(activities, metric="normalized_power")

        assert len(gains) == 1
        assert gains[0]["route_id"] == 10
        assert gains[0]["strava_id"] == 3
        assert gains[0]["improvement_kmh"] > 0
        assert gains[0]["baseline_speed_kmh"] < gains[0]["average_speed_kmh"]

    def test_build_performance_gains_supports_total_kilojoules(self):
        activities = [
            EnrichedActivity(
                strava_id=index,
                start_lat=42.0,
                start_lon=-71.0,
                distance_m=5000,
                elevation_gain_m=100,
                average_speed_mps=5.0,
                average_watts=200,
                start_time=datetime(2024, 1, index * 7, tzinfo=timezone.utc),
                elapsed_seconds=duration,
                moving_seconds=duration,
                route_id=10,
            )
            for index, duration in enumerate((1800, 3600, 5400), start=1)
        ]

        gains = build_performance_gains(activities, metric="total_kj")

        assert len(gains) == 1
        assert gains[0]["strava_id"] == 3
        assert gains[0]["metric_unit"] == "kJ"
        assert gains[0]["current_value"] == 1080
        assert gains[0]["improvement_watts"] is None

    def test_build_weekly_performance_gains_aggregates_by_week(self):
        activities = [
            EnrichedActivity(
                strava_id=1,
                start_lat=42.0,
                start_lon=-71.0,
                distance_m=5000,
                elevation_gain_m=100,
                average_speed_mps=5.0,
                average_watts=200,
                np_20m_watts=200,
                start_time=datetime(2024, 1, 1, tzinfo=timezone.utc),
                elapsed_seconds=1800,
                moving_seconds=1800,
                route_id=10,
            ),
            EnrichedActivity(
                strava_id=2,
                start_lat=42.0,
                start_lon=-71.0,
                distance_m=5000,
                elevation_gain_m=100,
                average_speed_mps=6.0,
                average_watts=220,
                np_20m_watts=220,
                start_time=datetime(2024, 1, 8, tzinfo=timezone.utc),
                elapsed_seconds=1800,
                moving_seconds=1800,
                route_id=10,
            ),
            EnrichedActivity(
                strava_id=3,
                start_lat=42.0,
                start_lon=-71.0,
                distance_m=5000,
                elevation_gain_m=100,
                average_speed_mps=7.0,
                average_watts=260,
                np_20m_watts=260,
                start_time=datetime(2024, 1, 15, tzinfo=timezone.utc),
                elapsed_seconds=1800,
                moving_seconds=1800,
                route_id=10,
            ),
            EnrichedActivity(
                strava_id=4,
                start_lat=42.0,
                start_lon=-71.0,
                distance_m=5000,
                elevation_gain_m=100,
                average_speed_mps=6.5,
                average_watts=240,
                np_20m_watts=240,
                start_time=datetime(2024, 1, 22, tzinfo=timezone.utc),
                elapsed_seconds=1800,
                moving_seconds=1800,
                route_id=11,
            ),
        ]

        weeks = build_weekly_performance_gains(activities, metric="normalized_power")

        assert weeks
        gain_week = next(week for week in weeks if week["total_improvement"] > 0)
        assert gain_week["route_names"]
        assert gain_week["ride_count"] >= 1
        assert "previous_week_hard_sessions" in gain_week
        assert gain_week["previous_week_hard_sessions"] >= 0
        assert "training_summary" in gain_week
        assert "key_driver" in gain_week
        assert "hard sessions" in gain_week["training_summary"].lower()
        assert "last week" in gain_week["training_summary"].lower()

    def test_weekly_performance_gains_fills_weeks_without_rides_or_gains(self):
        activities = [
            EnrichedActivity(
                strava_id=index,
                start_lat=42.0,
                start_lon=-71.0,
                distance_m=5000,
                elevation_gain_m=100,
                average_speed_mps=5.0,
                np_20m_watts=power,
                start_time=datetime(2024, 1, day, tzinfo=timezone.utc),
                elapsed_seconds=1800,
                moving_seconds=1800,
                route_id=10,
            )
            for index, (day, power) in enumerate(((1, 200), (22, 250)), start=1)
        ]

        weeks = build_weekly_performance_gains(activities, metric="normalized_power")

        assert [week["week"] for week in weeks] == [
            "2024-W01", "2024-W02", "2024-W03", "2024-W04"
        ]
        assert [week["ride_count"] for week in weeks] == [1, 0, 0, 1]
        assert [week["total_improvement"] for week in weeks[:3]] == [0, 0, 0]

    def test_build_weekly_performance_gains_includes_more_than_ten_gain_weeks(self):
        activities = [
            EnrichedActivity(
                strava_id=index,
                start_lat=42.0,
                start_lon=-71.0,
                distance_m=5000,
                elevation_gain_m=100,
                average_speed_mps=5.0,
                np_20m_watts=float(100 + index * 10),
                start_time=datetime(2024, 1, 1, tzinfo=timezone.utc) + timedelta(weeks=index - 1),
                elapsed_seconds=1800,
                moving_seconds=1800,
                route_id=10,
            )
            for index in range(1, 25)
        ]

        weeks = build_weekly_performance_gains(activities, metric="normalized_power")

        assert len(weeks) > 10
        assert weeks[-1]["week"] == "2024-W24"

    def test_hard_sessions_use_personal_rolling_power_threshold(self):
        baseline_activities = [
            EnrichedActivity(
                strava_id=index,
                start_lat=42.0,
                start_lon=-71.0,
                distance_m=5000,
                elevation_gain_m=100,
                average_speed_mps=5.0,
                np_20m_watts=float(100 + index * 10),
                start_time=datetime(2024, 1, 1, tzinfo=timezone.utc)
                + timedelta(weeks=index - 1),
                elapsed_seconds=1800,
                moving_seconds=1800,
                route_id=10,
            )
            for index in range(1, 11)
        ]
        current_week = [
            EnrichedActivity(
                strava_id=10 + index,
                start_lat=42.0,
                start_lon=-71.0,
                distance_m=5000,
                elevation_gain_m=100,
                average_speed_mps=5.0,
                np_20m_watts=power,
                start_time=datetime(2024, 3, 11 + index, tzinfo=timezone.utc),
                elapsed_seconds=1800,
                moving_seconds=1800,
                route_id=10,
            )
            for index, power in enumerate((200, 150))
        ]

        weeks = build_weekly_performance_gains(
            baseline_activities + current_week,
            metric="normalized_power",
        )
        current_row = next(week for week in weeks if week["week"] == "2024-W11")

        assert current_row["hard_session_count"] == 1
