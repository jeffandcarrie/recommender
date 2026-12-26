# Strava Recommender

This project recommends cycling routes using your Strava ride history and weather data.

## Requirements

- Python 3.11+
- uv

## Install dependencies

From the project root:

```bash
uv sync
```

## Configuration

Create a `.env` file in the project root with your Strava credentials:

```env
STRAVA_CLIENT_ID=12345
STRAVA_CLIENT_SECRET=your_strava_client_secret
PUBLIC_BASE_URL=http://localhost:5173
SESSION_SECRET=replace-with-a-long-random-secret
# Optional if you already have a refresh token you want to use:
# STRAVA_REFRESH_TOKEN=your_refresh_token
```

Generate a session secret with `python -c 'import secrets; print(secrets.token_urlsafe(32))'`.
For a public HTTPS URL, set `PUBLIC_BASE_URL` to that exact origin; the session cookie is
automatically marked secure for HTTPS. Register the hostname portion with your Strava app as
its Authorization Callback Domain. Keep the Strava client secret and session secret private.

## Web sign-in and multi-user mode

The web app uses Strava OAuth to identify each athlete. On sign-in, a user authorizes access to
their rides, and the app stores their tokens, activities, routes, model, and sync status under
`DATA_DIR/users/<strava-athlete-id>` with owner-only directory permissions. The API only reads
the current athlete's directory.
Existing CLI data in the root of `DATA_DIR` is not automatically assigned to a web user; use
**Sync Strava** to populate that athlete's isolated directory.

Start the backend and UI as described below, open the UI, and select **Continue with Strava**.
After signing in, use **Sync Strava** to import activities, enrich weather, cluster routes, and
train that user's recommendation model. The first web sync skips historical weather lookups to
speed up import. Existing accounts do one full activity-list scan after upgrade to discover newly
supported VirtualRides, while skipping power-stream requests for already-known activities. Later
syncs fetch from the most recent saved activity with a one-week overlap and process only new rides.
Virtual and GPS-less rides are kept in weekly training totals but are not weather-enriched or
clustered into routes. For local development, the Strava callback is proxied through Vite. When
using ngrok, set `PUBLIC_BASE_URL` to the ngrok HTTPS origin and register that hostname in the
Strava app settings.

## CLI authorization (single-user workflow)

Authenticate with Strava so the app can fetch your activities:

```bash
uv run strava-recommender auth
```

This opens a browser for the local CLI OAuth flow and saves tokens in the root data directory.
CLI commands continue to use this single-user data directory; the multi-user web app uses the
per-athlete directories described above.

## Run the sync

To fetch your cycling activities and enrich them with historical weather data:

```bash
uv run strava-recommender sync
```

This command:

- fetches cycling activities from Strava
- keeps virtual and GPS-less rides for weekly activity totals
- enriches geolocated outdoor rides with weather data
- clusters only geolocated outdoor rides into route patterns
- stores the results locally

## Useful follow-up commands

```bash
uv run strava-recommender cluster
uv run strava-recommender train
```

The `cluster` step groups rides into route patterns, and `train` trains the ML model.

## Run the backend

Start the FastAPI backend from the project root:

```bash
uv run uvicorn strava_recommender.api.app:app --reload --host 127.0.0.1 --port 8000
```

This serves the API at:

```text
http://127.0.0.1:8000
```

## Run the UI

In a second terminal, start the Vite frontend:

```bash
cd web
npm install
npm run dev -- --host 0.0.0.0
```

The UI runs at:

```text
http://localhost:5173
```

The frontend is configured to proxy `/api` requests to the backend at `http://127.0.0.1:8000`.

### Frontend configuration

Create a `web/.env` file to override the default map center and chart defaults without editing the code:

```env
VITE_MAP_CENTER_LAT=42.0837
VITE_MAP_CENTER_LON=-71.3967
VITE_MAP_ZOOM=11
VITE_DEFAULT_METRIC=distance_km
VITE_DEFAULT_BUCKET=week
```

These values control the initial map area and the default metrics chart selection. You can change them to your own city or the area you want to share with others.

## Full app flow

```bash
uv sync
uv run strava-recommender auth
uv run strava-recommender sync
uv run uvicorn strava_recommender.api.app:app --reload --host 127.0.0.1 --port 8000
cd web
npm install
npm run dev -- --host 0.0.0.0
```

Then open:

```text
http://localhost:5173
```
