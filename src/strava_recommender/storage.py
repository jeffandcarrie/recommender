import json
from pathlib import Path
from typing import TYPE_CHECKING, Optional

import joblib

from strava_recommender.config import get_settings

if TYPE_CHECKING:
    from sklearn.pipeline import Pipeline

    from strava_recommender.models.activity import EnrichedActivity
    from strava_recommender.models.route import Route


def _data_dir(user_id: int | None = None) -> Path:
    data_dir = get_settings().ensure_data_dir()
    if user_id is None:
        return data_dir
    if user_id <= 0:
        raise ValueError("user_id must be a positive Strava athlete ID")

    users_dir = data_dir / "users"
    users_dir.mkdir(mode=0o700, parents=True, exist_ok=True)
    users_dir.chmod(0o700)
    user_dir = users_dir / str(user_id)
    user_dir.mkdir(mode=0o700, exist_ok=True)
    user_dir.chmod(0o700)
    return user_dir


def _write_json(path: Path, data: object) -> None:
    path.write_text(json.dumps(data, indent=2))
    path.chmod(0o600)


# --- Activities ---

def save_activities(activities: list["EnrichedActivity"], *, user_id: int | None = None) -> Path:
    path = _data_dir(user_id) / "activities.json"
    _write_json(path, [a.model_dump(mode="json") for a in activities])
    return path


def load_activities(*, user_id: int | None = None) -> list["EnrichedActivity"]:
    from strava_recommender.models.activity import EnrichedActivity

    path = _data_dir(user_id) / "activities.json"
    if not path.exists():
        return []
    return [EnrichedActivity.model_validate(a) for a in json.loads(path.read_text())]


# --- Routes ---

def save_routes(routes: list["Route"], *, user_id: int | None = None) -> Path:
    path = _data_dir(user_id) / "routes.json"
    _write_json(path, [r.model_dump(mode="json") for r in routes])
    return path


def load_routes(*, user_id: int | None = None) -> list["Route"]:
    from strava_recommender.models.route import Route

    path = _data_dir(user_id) / "routes.json"
    if not path.exists():
        return []
    return [Route.model_validate(r) for r in json.loads(path.read_text())]


# --- ML Model ---

def save_model(
    pipeline: "Pipeline", name: str = "model_speed", *, user_id: int | None = None
) -> Path:
    path = _data_dir(user_id) / f"{name}.joblib"
    joblib.dump(pipeline, path)
    path.chmod(0o600)
    return path


def load_model(name: str = "model_speed", *, user_id: int | None = None) -> "Pipeline":
    path = _data_dir(user_id) / f"{name}.joblib"
    return joblib.load(path)


# --- Weather Cache ---

def _weather_cache_path(user_id: int | None = None) -> Path:
    return _data_dir(user_id) / "weather_cache.json"


def load_weather_cache(*, user_id: int | None = None) -> dict[str, dict]:
    path = _weather_cache_path(user_id)
    if not path.exists():
        return {}
    return json.loads(path.read_text())


def save_weather_cache(cache: dict[str, dict], *, user_id: int | None = None) -> None:
    _write_json(_weather_cache_path(user_id), cache)


# --- Tokens ---

def save_tokens(tokens: dict, *, user_id: int | None = None) -> Path:
    path = _data_dir(user_id) / "tokens.json"
    _write_json(path, tokens)
    return path


def load_tokens(*, user_id: int | None = None) -> Optional[dict]:
    path = _data_dir(user_id) / "tokens.json"
    if not path.exists():
        return None
    return json.loads(path.read_text())


def save_sync_status(status: dict, *, user_id: int) -> None:
    _write_json(_data_dir(user_id) / "sync_status.json", status)


def load_sync_status(*, user_id: int) -> dict:
    path = _data_dir(user_id) / "sync_status.json"
    if not path.exists():
        return {"status": "idle"}
    return json.loads(path.read_text())
