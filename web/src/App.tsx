/// <reference types="vite/client" />

import { useEffect, useState } from "react";
import { useMutation, useQuery, useQueryClient } from "@tanstack/react-query";
import {
  CircleMarker,
  MapContainer,
  Polyline,
  TileLayer,
  Tooltip as LeafletTooltip,
} from "react-leaflet";
import {
  CartesianGrid,
  Line,
  LineChart,
  ResponsiveContainer,
  Scatter,
  ScatterChart,
  Tooltip,
  XAxis,
  YAxis,
  ZAxis,
} from "recharts";
import {
  Bucket,
  ClusteredRoute,
  GainMetric,
  Metric,
  Recommendation,
  SyncHistoryRange,
  ApiError,
  fetchMe,
  fetchActivities,
  fetchHeadwindScatter,
  fetchPerformanceGains,
  fetchRecommend,
  fetchRoutes,
  fetchTimeseries,
  fetchWeeklyPerformanceGains,
  fetchSyncStatus,
  logout,
  startSync,
} from "./api";
import {
  UnitSystem,
  UnitsContext,
  c,
  distUnit,
  elevUnit,
  km,
  kmh,
  m,
  mps,
  speedUnit,
  tempUnit,
  useUnits,
  windUnit,
} from "./units";

type MetricMeta = {
  value: Metric;
  label: string;
  unit: (u: UnitSystem) => string;
  convert: (v: number, u: UnitSystem) => number;
};

const readNumberEnv = (name: string, fallback: number) => {
  const value = Number(import.meta.env[name]);
  return Number.isFinite(value) ? value : fallback;
};

const readMetricEnv = (name: string, fallback: Metric): Metric => {
  const valid: Metric[] = [
    "average_watts",
    "weighted_average_watts",
    "average_speed_kmh",
    "distance_km",
    "elevation_gain_m",
    "moving_minutes",
  ];
  const value = import.meta.env[name] as string | undefined;
  return valid.includes(value as Metric) ? (value as Metric) : fallback;
};

const readBucketEnv = (name: string, fallback: Bucket): Bucket => {
  const value = import.meta.env[name] as string | undefined;
  return value === "month" || value === "week" ? (value as Bucket) : fallback;
};

const APP_CONFIG = {
  mapCenter: [
    readNumberEnv("VITE_MAP_CENTER_LAT", 42.0837),
    readNumberEnv("VITE_MAP_CENTER_LON", -71.3967),
  ] as [number, number],
  mapZoom: Math.round(readNumberEnv("VITE_MAP_ZOOM", 11)),
  defaultMetric: readMetricEnv("VITE_DEFAULT_METRIC", "distance_km"),
  defaultBucket: readBucketEnv("VITE_DEFAULT_BUCKET", "week"),
};

const METRICS: MetricMeta[] = [
  { value: "average_watts", label: "Average Watts", unit: () => "W", convert: (v) => v },
  { value: "weighted_average_watts", label: "Weighted Avg Watts", unit: () => "W", convert: (v) => v },
  { value: "average_speed_kmh", label: "Average Speed", unit: speedUnit, convert: kmh },
  { value: "distance_km", label: "Distance", unit: distUnit, convert: km },
  { value: "elevation_gain_m", label: "Elevation Gain", unit: elevUnit, convert: m },
  { value: "moving_minutes", label: "Moving Time", unit: () => "min", convert: (v) => v },
];

function TimeseriesCard() {
  const units = useUnits();
  const [metric, setMetric] = useState<Metric>(APP_CONFIG.defaultMetric);
  const [bucket, setBucket] = useState<Bucket>(APP_CONFIG.defaultBucket);
  const { data, isLoading, error } = useQuery({
    queryKey: ["timeseries", metric, bucket],
    queryFn: () => fetchTimeseries(metric, bucket),
  });
  const meta = METRICS.find((m) => m.value === metric)!;
  const unit = meta.unit(units);
  const points = data?.map((p) => ({ ...p, value: meta.convert(p.value, units) }));

  return (
    <div className="card">
      <div className="controls">
        <select value={metric} onChange={(e) => setMetric(e.target.value as Metric)}>
          {METRICS.map((m) => (
            <option key={m.value} value={m.value}>
              {m.label}
            </option>
          ))}
        </select>
        <select value={bucket} onChange={(e) => setBucket(e.target.value as Bucket)}>
          <option value="month">Monthly</option>
          <option value="week">Weekly</option>
        </select>
      </div>
      <h2>
        {meta.label} ({unit}) — {bucket === "month" ? "monthly" : "weekly"}{" "}
        {metric === "distance_km" || metric === "elevation_gain_m" || metric === "moving_minutes"
          ? "total"
          : "avg"}
      </h2>
      {isLoading && <div className="muted">Loading…</div>}
      {error && <div className="error">{(error as Error).message}</div>}
      {points && points.length === 0 && (
        <div className="muted">No data for this metric yet.</div>
      )}
      {points && points.length > 0 && (
        <ResponsiveContainer width="100%" height={280}>
          <LineChart data={points} margin={{ top: 8, right: 16, bottom: 8, left: 8 }}>
            <CartesianGrid stroke="#232834" strokeDasharray="3 3" />
            <XAxis dataKey="date" stroke="#9aa0a8" fontSize={11} />
            <YAxis stroke="#9aa0a8" fontSize={11} />
            <Tooltip
              contentStyle={{ background: "#161a22", border: "1px solid #2a3040" }}
              formatter={(value: number) => `${value.toFixed(1)} ${unit}`}
            />
            <Line
              type="monotone"
              dataKey="value"
              stroke="#fc4c02"
              strokeWidth={2}
              dot={{ r: 3 }}
            />
          </LineChart>
        </ResponsiveContainer>
      )}
    </div>
  );
}

function HeadwindScatterCard() {
  const units = useUnits();
  const { data, isLoading, error } = useQuery({
    queryKey: ["headwind"],
    queryFn: fetchHeadwindScatter,
  });

  const points = data?.map((p) => ({
    ...p,
    headwind: mps(p.headwind_mps, units),
    speed: kmh(p.average_speed_kmh, units),
    distance: km(p.distance_km, units),
  }));

  return (
    <div className="card">
      <h2>Speed vs. Headwind</h2>
      <p className="muted" style={{ marginTop: 0, fontSize: 12 }}>
        Positive headwind = wind against you. Each dot = one ride.
      </p>
      {isLoading && <div className="muted">Loading…</div>}
      {error && <div className="error">{(error as Error).message}</div>}
      {points && points.length === 0 && (
        <div className="muted">No weather-enriched activities with bearing data yet.</div>
      )}
      {points && points.length > 0 && (
        <ResponsiveContainer width="100%" height={280}>
          <ScatterChart margin={{ top: 8, right: 16, bottom: 8, left: 8 }}>
            <CartesianGrid stroke="#232834" strokeDasharray="3 3" />
            <XAxis
              type="number"
              dataKey="headwind"
              name="Headwind"
              unit={` ${windUnit(units)}`}
              stroke="#9aa0a8"
              fontSize={11}
            />
            <YAxis
              type="number"
              dataKey="speed"
              name="Avg speed"
              unit={` ${speedUnit(units)}`}
              stroke="#9aa0a8"
              fontSize={11}
            />
            <ZAxis type="number" dataKey="distance" range={[40, 240]} name="Distance" />
            <Tooltip
              cursor={{ strokeDasharray: "3 3" }}
              contentStyle={{ background: "#161a22", border: "1px solid #2a3040" }}
              formatter={(value: number, name: string) => {
                if (name === "Headwind") return `${value.toFixed(1)} ${windUnit(units)}`;
                if (name === "Avg speed") return `${value.toFixed(1)} ${speedUnit(units)}`;
                if (name === "Distance") return `${value.toFixed(1)} ${distUnit(units)}`;
                return value;
              }}
            />
            <Scatter data={points} fill="#fc4c02" fillOpacity={0.6} />
          </ScatterChart>
        </ResponsiveContainer>
      )}
    </div>
  );
}

function SummaryCard() {
  const units = useUnits();
  const { data } = useQuery({ queryKey: ["activities"], queryFn: fetchActivities });

  if (!data) return null;

  const total = data.length;
  const totalKm = data.reduce((s, a) => s + a.distance_km, 0);
  const totalElev = data.reduce((s, a) => s + a.elevation_gain_m, 0);
  const withPower = data.filter((a) => a.average_watts != null);
  const avgWatts =
    withPower.length > 0
      ? withPower.reduce((s, a) => s + (a.average_watts ?? 0), 0) / withPower.length
      : null;
  const avgSpeed =
    total > 0 ? data.reduce((s, a) => s + a.average_speed_kmh, 0) / total : 0;

  return (
    <div className="card">
      <h2>Lifetime</h2>
      <div className="stat-grid">
        <div className="stat">
          <div className="label">Rides</div>
          <div className="value">{total}</div>
        </div>
        <div className="stat">
          <div className="label">Distance</div>
          <div className="value">
            {km(totalKm, units).toFixed(0)} {distUnit(units)}
          </div>
        </div>
        <div className="stat">
          <div className="label">Elevation</div>
          <div className="value">
            {m(totalElev, units).toFixed(0)} {elevUnit(units)}
          </div>
        </div>
        <div className="stat">
          <div className="label">Avg speed</div>
          <div className="value">
            {kmh(avgSpeed, units).toFixed(1)} {speedUnit(units)}
          </div>
        </div>
        <div className="stat">
          <div className="label">Avg watts</div>
          <div className="value">
            {avgWatts != null ? `${avgWatts.toFixed(0)} W` : "—"}
          </div>
        </div>
      </div>
    </div>
  );
}

function windLabel(alignment: number | null): string {
  if (alignment == null) return "—";
  if (alignment > 0.5) return "Tailwind";
  if (alignment < -0.5) return "Headwind";
  return "Crosswind";
}

function compassFromDeg(deg: number): string {
  const dirs = ["N", "NE", "E", "SE", "S", "SW", "W", "NW"];
  return dirs[Math.round(((deg % 360) / 45)) % 8];
}

function formatTime(minutes: number): string {
  const h = Math.floor(minutes / 60);
  const m = Math.round(minutes % 60);
  return h > 0 ? `${h}h${m.toString().padStart(2, "0")}m` : `${m}m`;
}

function formatIsoWeek(dateInput: string): string {
  const date = new Date(dateInput);
  if (Number.isNaN(date.getTime())) return "—";

  const isoDate = new Date(Date.UTC(date.getUTCFullYear(), date.getUTCMonth(), date.getUTCDate()));
  const day = isoDate.getUTCDay() || 7;
  isoDate.setUTCDate(isoDate.getUTCDate() + 4 - day);

  const yearStart = new Date(Date.UTC(isoDate.getUTCFullYear(), 0, 1));
  const weekNumber = Math.ceil((((isoDate.getTime() - yearStart.getTime()) / 86400000) + 1) / 7);
  return `${isoDate.getUTCFullYear()}-W${weekNumber}`;
}

function formatIsoWeekRange(dateInput: string): string {
  const start = new Date(`${dateInput.slice(0, 10)}T00:00:00Z`);
  if (Number.isNaN(start.getTime())) return "—";
  const end = new Date(start);
  end.setUTCDate(end.getUTCDate() + 6);
  const formatDate = (date: Date) =>
    date.toLocaleDateString(undefined, { month: "short", day: "numeric", timeZone: "UTC" });
  return `${formatDate(start)}–${formatDate(end)}, ${end.getUTCFullYear()}`;
}

function parseDuration(input: string): number | null {
  const s = input.trim().toLowerCase();
  if (!s) return null;
  // Accept "1h30m", "90m", "90", "1.5h", "1:30"
  const colon = s.match(/^(\d+):(\d{1,2})$/);
  if (colon) return Number(colon[1]) * 60 + Number(colon[2]);
  const hm = s.match(/^(?:(\d+(?:\.\d+)?)h)?\s*(?:(\d+)m)?$/);
  if (hm && (hm[1] || hm[2])) return (Number(hm[1] || 0)) * 60 + Number(hm[2] || 0);
  const numeric = Number(s);
  if (!Number.isNaN(numeric)) return numeric;
  return null;
}

function PerformanceGainCard({ metric }: { metric: GainMetric }) {
  const { data, isLoading, error } = useQuery({
    queryKey: ["performance-gains", metric],
    queryFn: () => fetchPerformanceGains(metric),
  });

  return (
    <div className="card">
      <h2>Performance gains by ride type</h2>
      <p className="muted" style={{ marginTop: 0, fontSize: 12 }}>
        Biggest positive gains versus each route&apos;s historical baseline. Higher is better.
      </p>
      {isLoading && <div className="muted">Loading gains…</div>}
      {error && <div className="error">{(error as Error).message}</div>}
      {data && data.length === 0 && (
        <div className="muted">
          {metric === "normalized_power"
            ? "No comparable rides with normalized power recorded yet."
            : "Not enough repeated route history with average-power data to compare work."}
        </div>
      )}
      {data && data.length > 0 && (
        <div className="routes-list">
          {data.slice(0, 8).map((row) => (
            <div key={row.strava_id} className="route-row">
              <div className="route-row-head">
                <span className="route-row-title">
                  {row.label || `Route ${row.route_id}`}
                  {row.location_name && (
                    <span className="muted"> — {row.location_name}</span>
                  )}
                </span>
                <span className="muted" style={{ fontSize: 12 }}>
                  +{row.improvement_value.toFixed(0)} {row.metric_unit}
                </span>
              </div>
              <div className="route-row-weather">
                <span>{new Date(row.start_time).toLocaleDateString()}</span>
                <span>
                  {row.power_metric} {row.current_value.toFixed(0)} {row.metric_unit} vs {row.baseline_value.toFixed(0)} {row.metric_unit}
                </span>
                <span>
                  {row.weather_condition || "—"} · {row.temp_c.toFixed(0)}°C
                </span>
                {row.weighted_average_watts != null && (
                  <span>{row.weighted_average_watts.toFixed(0)} W avg effort</span>
                )}
              </div>
            </div>
          ))}
        </div>
      )}
    </div>
  );
}

function WeeklyPerformanceGainCard({
  metric,
  setMetric,
}: {
  metric: GainMetric;
  setMetric: (metric: GainMetric) => void;
}) {
  const units = useUnits();
  const [expandedWeek, setExpandedWeek] = useState<string | null>(null);
  const { data, isLoading, error } = useQuery({
    queryKey: ["weekly-performance-gains", metric],
    queryFn: () => fetchWeeklyPerformanceGains(metric),
  });
  const {
    data: activities,
    isLoading: activitiesLoading,
    error: activitiesError,
  } = useQuery({ queryKey: ["activities"], queryFn: fetchActivities });

  const chartData = data
    ? data
        .slice()
        .sort(
          (a, b) => new Date(a.week_start).getTime() - new Date(b.week_start).getTime(),
        )
        .map((row) => ({
          week: formatIsoWeek(row.week_start),
          volume_km: row.total_distance_km,
          gain: row.total_improvement,
        }))
    : [];

  return (
    <div className="card">
      <div className="route-row-head">
        <h2>Performance gains by week</h2>
        <select
          aria-label="Performance gain metric"
          value={metric}
          onChange={(event) => setMetric(event.target.value as GainMetric)}
        >
          <option value="normalized_power">Normalized power</option>
          <option value="total_kj">Total work (kJ)</option>
        </select>
      </div>
      <p className="muted" style={{ marginTop: 0, fontSize: 12 }}>
        Monday–Sunday weeks. Gain is versus the same route&apos;s median {metric === "normalized_power" ? "normalized power" : "total work"}.
      </p>
      {isLoading && <div className="muted">Loading weekly gains…</div>}
      {error && <div className="error">{(error as Error).message}</div>}
      {data && data.length === 0 && (
        <div className="muted">
          {metric === "normalized_power"
            ? "No rides with normalized power recorded yet."
            : "Not enough repeated route history with average-power data to compare work."}
        </div>
      )}
      {chartData.length > 0 && (
        <div style={{ height: 180, marginBottom: 18 }}>
          <ResponsiveContainer width="100%" height="100%">
            <LineChart data={chartData} margin={{ top: 8, right: 16, bottom: 8, left: 8 }}>
              <CartesianGrid stroke="#232834" strokeDasharray="3 3" />
              <XAxis dataKey="week" stroke="#9aa0a8" fontSize={11} />
              <YAxis yAxisId="left" stroke="#9aa0a8" fontSize={11} />
              <YAxis
                yAxisId="right"
                orientation="right"
                stroke="#9aa0a8"
                fontSize={11}
              />
              <Tooltip
                contentStyle={{ background: "#161a22", border: "1px solid #2a3040" }}
                formatter={(value: number, name: string) => {
                  if (name === "gain") return `${value.toFixed(0)} ${metric === "normalized_power" ? "W" : "kJ"}`;
                  if (name === "volume_km") return `${value.toFixed(0)} km`;
                  return value;
                }}
              />
              <Line
                yAxisId="left"
                type="monotone"
                dataKey="gain"
                stroke="#fc4c02"
                strokeWidth={2}
                dot={{ r: 3 }}
                name="gain"
              />
              <Line
                yAxisId="right"
                type="monotone"
                dataKey="volume_km"
                stroke="#0f8f47"
                strokeWidth={2}
                dot={{ r: 2 }}
                name="volume_km"
              />
            </LineChart>
          </ResponsiveContainer>
        </div>
      )}
      {data && data.length > 0 && (
        <div className="routes-list">
          {data.slice(-10).reverse().map((row) => {
            const weekStart = new Date(`${row.week_start.slice(0, 10)}T00:00:00Z`);
            const weekEnd = new Date(weekStart);
            weekEnd.setUTCDate(weekEnd.getUTCDate() + 7);
            const weekActivities = (activities ?? [])
              .filter((activity) => {
                const startTime = new Date(activity.start_time);
                return startTime >= weekStart && startTime < weekEnd;
              })
              .sort(
                (a, b) =>
                  new Date(b.start_time).getTime() - new Date(a.start_time).getTime(),
              );
            const isExpanded = expandedWeek === row.week;

            return (
              <div key={row.week} className="route-row">
                <div className="route-row-head">
                  <span className="route-row-title">{formatIsoWeekRange(row.week_start)}</span>
                  <span className="muted" style={{ fontSize: 12 }}>
                    +{row.total_improvement.toFixed(0)} {row.metric_unit}
                  </span>
                </div>
                <div className="route-row-weather">
                  <span>{row.key_driver}</span>
                  <button
                    className="week-rides-toggle"
                    type="button"
                    aria-label={`${isExpanded ? "Hide" : "Show"} activities for ${formatIsoWeekRange(
                      row.week_start,
                    )}`}
                    aria-expanded={isExpanded}
                    aria-controls={`week-activities-${row.week}`}
                    onClick={() => setExpandedWeek(isExpanded ? null : row.week)}
                  >
                    {row.ride_count} rides
                  </button>
                  <span>{row.hard_session_count} hard sessions</span>
                </div>
                <div className="muted" style={{ fontSize: 12, marginTop: 6 }}>
                  {row.training_summary}
                </div>
                <div className="muted" style={{ fontSize: 12, marginTop: 2 }}>
                  Route mix: {row.route_names.slice(0, 3).join(" · ") || "No route gains"}
                </div>
                {isExpanded && (
                  <div className="week-activities" id={`week-activities-${row.week}`}>
                    {activitiesLoading && <div className="muted">Loading activities…</div>}
                    {activitiesError && (
                      <div className="error">{(activitiesError as Error).message}</div>
                    )}
                    {!activitiesLoading &&
                      !activitiesError &&
                      weekActivities.map((activity) => (
                        <a
                          className="week-activity-link"
                          href={`https://www.strava.com/activities/${activity.strava_id}`}
                          key={activity.strava_id}
                          target="_blank"
                          rel="noreferrer"
                        >
                          <span>
                            {new Date(activity.start_time).toLocaleString(undefined, {
                              dateStyle: "medium",
                              timeStyle: "short",
                            })}
                          </span>
                          <span>
                            {km(activity.distance_km, units).toFixed(1)} {distUnit(units)}
                          </span>
                          <span>
                            {activity.average_watts == null
                              ? "No power"
                              : `${activity.average_watts.toFixed(0)} W`}
                          </span>
                        </a>
                      ))}
                    {!activitiesLoading &&
                      !activitiesError &&
                      weekActivities.length === 0 && (
                        <div className="muted">No matching activities found.</div>
                      )}
                  </div>
                )}
              </div>
            );
          })}
        </div>
      )}
    </div>
  );
}

function RecommendationItem({ rec, rank }: { rec: Recommendation; rank: number }) {
  const units = useUnits();
  const latest = rec.sample_activities[0];
  return (
    <div className="rec">
      <div className="rec-head">
        <span className="rec-rank">#{rank}</span>
        <span className="rec-title">
          {rec.label || `Route ${rec.route_id}`}
          {rec.location_name && (
            <span className="muted"> — {rec.location_name}</span>
          )}
        </span>
        <span className="rec-speed">
          {kmh(rec.predicted_speed_kmh, units).toFixed(1)} {speedUnit(units)}
        </span>
      </div>
      <div className="rec-meta">
        <span>
          {km(rec.avg_distance_km, units).toFixed(1)} {distUnit(units)}
        </span>
        <span>
          {m(rec.avg_elevation_gain_m, units).toFixed(0)} {elevUnit(units)} elev
        </span>
        <span>{formatTime(rec.estimated_time_minutes)}</span>
        {rec.direction && <span>{rec.direction}</span>}
        <span>{windLabel(rec.wind_alignment)}</span>
        {rec.weather && (
          <span>
            {rec.weather.weather_condition}{" "}
            {c(rec.weather.temp_c, units).toFixed(0)}
            {tempUnit(units)} · wind {mps(rec.weather.wind_speed_mps, units).toFixed(1)}{" "}
            {windUnit(units)} {compassFromDeg(rec.weather.wind_deg)}
          </span>
        )}
      </div>
      {rec.sample_activities.length > 0 && (
        <div className="rec-links">
          <div className="muted" style={{ fontSize: 12, marginBottom: 4 }}>
            Recent rides on this route:
          </div>
          {latest && (
            <a
              href={`https://www.strava.com/activities/${latest.strava_id}`}
              target="_blank"
              rel="noreferrer"
            >
              latest: {new Date(latest.start_time).toLocaleDateString()}
            </a>
          )}
          {rec.sample_activities.slice(1).map((a) => (
            <a
              key={a.strava_id}
              href={`https://www.strava.com/activities/${a.strava_id}`}
              target="_blank"
              rel="noreferrer"
            >
              {new Date(a.start_time).toLocaleDateString()}
            </a>
          ))}
        </div>
      )}
    </div>
  );
}

function RecommendCard() {
  const [topN, setTopN] = useState(3);
  const [duration, setDuration] = useState("");
  const [durationError, setDurationError] = useState<string | null>(null);

  const mutation = useMutation({
    mutationFn: () => {
      let minutes: number | undefined;
      if (duration.trim()) {
        const parsed = parseDuration(duration);
        if (parsed == null || parsed <= 0) {
          throw new Error(`Couldn't parse duration "${duration}". Try "90m", "1h30m", or "1:30".`);
        }
        minutes = parsed;
      }
      return fetchRecommend(topN, minutes);
    },
    onError: (e) => setDurationError((e as Error).message),
    onMutate: () => setDurationError(null),
  });

  return (
    <div className="card">
      <h2>Recommendations</h2>
      <div className="controls">
        <select
          value={topN}
          onChange={(e) => setTopN(Number(e.target.value))}
        >
          {[1, 3, 5, 10].map((n) => (
            <option key={n} value={n}>
              Top {n}
            </option>
          ))}
        </select>
        <input
          type="text"
          placeholder="duration (e.g. 1h30m)"
          value={duration}
          onChange={(e) => setDuration(e.target.value)}
          style={{
            background: "#0f1115",
            color: "#e6e8ec",
            border: "1px solid #2a3040",
            borderRadius: 4,
            padding: "6px 10px",
            fontSize: 13,
            width: 180,
          }}
        />
        <button
          className="btn"
          onClick={() => mutation.mutate()}
          disabled={mutation.isPending}
        >
          {mutation.isPending ? "Computing…" : "Recommend"}
        </button>
      </div>
      <div className="muted" style={{ fontSize: 12, marginBottom: 8 }}>
        Leave duration blank for any length. Routes within 70–100% of your time budget are returned.
      </div>
      {durationError && <div className="error">{durationError}</div>}
      {mutation.data && mutation.data.length === 0 && !mutation.isPending && (
        <div className="muted">No recommendations match your criteria.</div>
      )}
      {mutation.data &&
        mutation.data.map((rec, i) => (
          <RecommendationItem key={rec.route_id} rec={rec} rank={i + 1} />
        ))}
    </div>
  );
}

// wind_deg is the direction the wind is coming FROM. We project the tail in the
// direction the wind is blowing TOWARD, scaled to the map by approximate metres-per-degree.
function windTailLatLng(r: ClusteredRoute): [number, number] | null {
  if (!r.weather) return null;
  const speed = r.weather.wind_speed_mps;
  // Make the tail clearly visible and long enough to read from a distance.
  const meters = Math.min(35_000, 2500 + speed * 2500);
  const towardRad = ((r.weather.wind_deg + 180) * Math.PI) / 180;
  const dLat = (meters * Math.cos(towardRad)) / 111_320;
  const dLon =
    (meters * Math.sin(towardRad)) /
    (111_320 * Math.cos((r.centroid_lat * Math.PI) / 180));
  return [r.centroid_lat + dLat, r.centroid_lon + dLon];
}

function RoutesMap({
  routes,
  hoveredId,
  onHover,
  selectedId,
  onSelect,
}: {
  routes: ClusteredRoute[];
  hoveredId: number | null;
  onHover: (id: number | null) => void;
  selectedId: number | null;
  onSelect: (id: number) => void;
}) {
  return (
    <MapContainer
      className="routes-map"
      center={APP_CONFIG.mapCenter}
      zoom={APP_CONFIG.mapZoom}
      scrollWheelZoom={true}
    >
      <TileLayer
        url="https://tile.openstreetmap.org/{z}/{x}/{y}.png"
        attribution='&copy; <a href="https://www.openstreetmap.org/copyright">OpenStreetMap</a> contributors'
        maxZoom={19}
      />
      {routes.map((r) => {
        const isHovered = hoveredId === r.route_id || selectedId === r.route_id;
        const radius = 5 + Math.min(10, Math.log2(r.activity_count + 1) * 2);
        const tail = windTailLatLng(r);
        return (
          <CircleMarker
            key={r.route_id}
            center={[r.centroid_lat, r.centroid_lon]}
            radius={radius}
            pathOptions={{
              color: isHovered ? "#ffd1bf" : "#161a22",
              weight: isHovered ? 2 : 1,
              fillColor: "#fc4c02",
              fillOpacity: isHovered ? 1 : 0.8,
            }}
            eventHandlers={{
              mouseover: () => onHover(r.route_id),
              mouseout: () => onHover(null),
              click: () => onSelect(r.route_id),
            }}
          >
            <LeafletTooltip direction="top" offset={[0, -radius]}>
              {r.label || `Route ${r.route_id}`} · click to view rides
              {r.weather && (
                <>
                  {" — "}
                  {r.weather.weather_condition || "—"}{" "}
                  {Math.round(r.weather.temp_c)}°C, wind{" "}
                  {r.weather.wind_speed_mps.toFixed(1)} m/s
                </>
              )}
            </LeafletTooltip>
            {tail && (
              <Polyline
                positions={[[r.centroid_lat, r.centroid_lon], tail]}
                pathOptions={{ color: "#0f8f47", weight: 8, opacity: 1, lineCap: "round", lineJoin: "round" }}
              />
            )}
          </CircleMarker>
        );
      })}
    </MapContainer>
  );
}

function RoutesCard() {
  const units = useUnits();
  const [hoveredId, setHoveredId] = useState<number | null>(null);
  const [selectedRouteId, setSelectedRouteId] = useState<number | null>(null);
  const [routeHistoryRange, setRouteHistoryRange] = useState<"six-months" | "all">(
    "six-months",
  );
  const sixMonthsAgo = new Date();
  sixMonthsAgo.setMonth(sixMonthsAgo.getMonth() - 6);
  const { data, isLoading, error } = useQuery({
    queryKey: ["routes", "with-weather"],
    queryFn: () => fetchRoutes(true),
    staleTime: 5 * 60 * 1000,
  });
  const {
    data: activities,
    isLoading: activitiesLoading,
    error: activitiesError,
  } = useQuery({ queryKey: ["activities"], queryFn: fetchActivities });

  const sorted = data
    ? [...data].sort((a, b) => b.activity_count - a.activity_count)
    : [];

  return (
    <div className="card">
      <h2>Route starting points</h2>
      <p className="muted" style={{ marginTop: 0, fontSize: 12 }}>
        Current weather at each cluster's centroid. Green tail = wind blowing from that
        direction. Dot size scales with ride count.
      </p>
      {isLoading && <div className="muted">Loading current weather…</div>}
      {error && <div className="error">{(error as Error).message}</div>}
      {sorted.length > 0 && (
        <>
          <RoutesMap
            routes={sorted}
            hoveredId={hoveredId}
            onHover={setHoveredId}
            selectedId={selectedRouteId}
            onSelect={(id) => setSelectedRouteId((current) => current === id ? null : id)}
          />
          <div className="routes-list">
            {sorted.map((r) => {
              const isSelected = selectedRouteId === r.route_id;
              const routeActivities = (activities ?? [])
                .filter(
                  (activity) =>
                    activity.route_id === r.route_id &&
                    (routeHistoryRange === "all" ||
                      new Date(activity.start_time) >= sixMonthsAgo),
                )
                .sort(
                  (a, b) =>
                    new Date(b.start_time).getTime() - new Date(a.start_time).getTime(),
                );

              return (
                <div
                  key={r.route_id}
                  className={`route-row${hoveredId === r.route_id || isSelected ? " hovered" : ""}`}
                  onMouseEnter={() => setHoveredId(r.route_id)}
                  onMouseLeave={() => setHoveredId(null)}
                >
                  <div className="route-row-head">
                    <button
                      className="route-select-button"
                      type="button"
                      aria-expanded={isSelected}
                      aria-controls={`route-activities-${r.route_id}`}
                      onClick={() =>
                        setSelectedRouteId((current) =>
                          current === r.route_id ? null : r.route_id,
                        )
                      }
                    >
                      {r.label || `Route ${r.route_id}`}
                      {r.location_name && (
                        <span className="muted"> — {r.location_name}</span>
                      )}
                    </button>
                    <span className="muted" style={{ fontSize: 12 }}>
                      {r.activity_count} ride{r.activity_count === 1 ? "" : "s"} ·{" "}
                      {km(r.avg_distance_m / 1000, units).toFixed(1)} {distUnit(units)}
                    </span>
                  </div>
                  {r.weather ? (
                    <div className="route-row-weather">
                      <span>
                        {r.weather.weather_condition || "—"}{" "}
                        {c(r.weather.temp_c, units).toFixed(0)}
                        {tempUnit(units)}
                      </span>
                      <span>
                        wind {mps(r.weather.wind_speed_mps, units).toFixed(1)}{" "}
                        {windUnit(units)} from {compassFromDeg(r.weather.wind_deg)}
                      </span>
                      {r.weather.direction && (
                        <span>
                          ride heads {r.weather.direction} ({windLabel(r.weather.wind_alignment)})
                        </span>
                      )}
                    </div>
                  ) : (
                    <div className="muted" style={{ fontSize: 12 }}>
                      Weather unavailable
                    </div>
                  )}
                  {isSelected && (
                    <div className="route-activities" id={`route-activities-${r.route_id}`}>
                      {activitiesLoading && <div className="muted">Loading rides…</div>}
                      {activitiesError && (
                        <div className="error">{(activitiesError as Error).message}</div>
                      )}
                      <div className="route-activity-controls">
                        <label htmlFor={`route-history-range-${r.route_id}`}>Show</label>
                        <select
                          id={`route-history-range-${r.route_id}`}
                          aria-label="Ride history range"
                          value={routeHistoryRange}
                          onChange={(event) =>
                            setRouteHistoryRange(event.target.value === "all" ? "all" : "six-months")
                          }
                        >
                          <option value="six-months">Last 6 months</option>
                          <option value="all">All time</option>
                        </select>
                        <span className="muted">
                          {routeActivities.length} ride
                          {routeActivities.length === 1 ? "" : "s"}
                        </span>
                      </div>
                      {!activitiesLoading &&
                        !activitiesError &&
                        routeActivities.map((activity) => (
                          <a
                            className="route-activity-link"
                            href={`https://www.strava.com/activities/${activity.strava_id}`}
                            key={activity.strava_id}
                            target="_blank"
                            rel="noreferrer"
                          >
                            <span>
                              {new Date(activity.start_time).toLocaleString(undefined, {
                                dateStyle: "medium",
                                timeStyle: "short",
                              })}
                            </span>
                            <span>
                              {km(activity.distance_km, units).toFixed(1)} {distUnit(units)}
                            </span>
                            <span>
                              {activity.average_watts == null
                                ? "No power"
                                : `${activity.average_watts.toFixed(0)} W`}
                            </span>
                          </a>
                        ))}
                      {!activitiesLoading &&
                        !activitiesError &&
                        routeActivities.length === 0 && (
                          <div className="muted">
                            {routeHistoryRange === "all"
                              ? "No rides found for this route."
                              : "No rides for this route in the last 6 months."}
                          </div>
                        )}
                    </div>
                  )}
                </div>
              );
            })}
          </div>
        </>
      )}
    </div>
  );
}

function UnitsToggle({
  units,
  setUnits,
}: {
  units: UnitSystem;
  setUnits: (u: UnitSystem) => void;
}) {
  return (
    <div className="units-toggle">
      <button
        className={units === "metric" ? "active" : ""}
        onClick={() => setUnits("metric")}
      >
        Metric
      </button>
      <button
        className={units === "imperial" ? "active" : ""}
        onClick={() => setUnits("imperial")}
      >
        Imperial
      </button>
    </div>
  );
}

export function App() {
  const [gainMetric, setGainMetric] = useState<GainMetric>("total_kj");
  const [syncHistoryRange, setSyncHistoryRange] =
    useState<SyncHistoryRange>("six_months");
  const queryClient = useQueryClient();
  const userQuery = useQuery({
    queryKey: ["me"],
    queryFn: fetchMe,
    retry: false,
  });
  const syncStatusQuery = useQuery({
    queryKey: ["sync-status"],
    queryFn: fetchSyncStatus,
    enabled: Boolean(userQuery.data),
    refetchInterval: (query) => query.state.data?.status === "running" ? 2000 : false,
  });
  const syncMutation = useMutation({
    mutationFn: startSync,
    onSuccess: () => queryClient.invalidateQueries({ queryKey: ["sync-status"] }),
  });
  const logoutMutation = useMutation({
    mutationFn: logout,
    onSuccess: () => {
      queryClient.clear();
      window.location.assign("/");
    },
  });
  const [units, setUnits] = useState<UnitSystem>(() => {
    const stored = localStorage.getItem("units");
    return stored === "imperial" ? "imperial" : "metric";
  });

  useEffect(() => {
    if (syncStatusQuery.data?.status === "completed") {
      queryClient.invalidateQueries();
    }
  }, [queryClient, syncStatusQuery.data?.status]);

  useEffect(() => {
    localStorage.setItem("units", units);
  }, [units]);

  if (userQuery.isLoading) {
    return <div className="app muted">Checking Strava sign-in…</div>;
  }

  if (!userQuery.data) {
    const authError = new URLSearchParams(window.location.search).get("auth_error");
    const message = userQuery.error instanceof ApiError && userQuery.error.status !== 401
      ? userQuery.error.message
      : authError
        ? "Strava authorization was cancelled. Sign in to continue."
        : null;
    return (
      <div className="app">
        <div className="card">
          <h1>Strava Recommender</h1>
          <p className="muted">Sign in with Strava to view your private cycling data.</p>
          {message && <p className="error">{message}</p>}
          <a className="btn" href="/auth/strava/login">Continue with Strava</a>
        </div>
      </div>
    );
  }

  const syncStatus = syncStatusQuery.data;

  return (
    <UnitsContext.Provider value={units}>
      <div className="app">
        <div className="header">
          <div>
            <h1>Strava Recommender</h1>
            <div className="subtitle">Cycling performance dashboard</div>
          </div>
          <div className="account-controls">
            <span className="muted">Strava athlete {userQuery.data.athlete_id}</span>
            <select
              className="sync-history-range"
              aria-label="Strava sync history range"
              value={syncHistoryRange}
              onChange={(event) =>
                setSyncHistoryRange(
                  event.target.value === "all_time" ? "all_time" : "six_months",
                )
              }
              disabled={syncMutation.isPending || syncStatus?.status === "running"}
            >
              <option value="six_months">Last 6 months</option>
              <option value="all_time">All time</option>
            </select>
            <button
              className="btn"
              onClick={() => syncMutation.mutate(syncHistoryRange)}
              disabled={syncMutation.isPending || syncStatus?.status === "running"}
            >
              {syncStatus?.status === "running" ? "Syncing…" : "Sync Strava"}
            </button>
            <button
              className="btn secondary-btn"
              onClick={() => logoutMutation.mutate()}
              disabled={logoutMutation.isPending}
            >
              Sign out
            </button>
            <UnitsToggle units={units} setUnits={setUnits} />
          </div>
        </div>
        {syncMutation.error && (
          <div className="error card">{(syncMutation.error as Error).message}</div>
        )}
        {syncStatus?.status === "running" && (
          <div className="card sync-progress">
            <div className="muted">{syncStatus.message || "Syncing your Strava data…"}</div>
            {syncStatus.current != null &&
              syncStatus.total != null &&
              syncStatus.total > 0 && (
                <progress value={syncStatus.current} max={syncStatus.total} />
              )}
            {syncStatus.latest_activity && (
              <div className="sync-latest muted">
                Latest ride:{" "}
                {new Date(syncStatus.latest_activity.start_time).toLocaleDateString()} ·{" "}
                {km(syncStatus.latest_activity.distance_km, units).toFixed(1)}{" "}
                {distUnit(units)} ·{" "}
                {kmh(syncStatus.latest_activity.average_speed_kmh, units).toFixed(1)}{" "}
                {speedUnit(units)}
                {syncStatus.latest_activity.average_watts != null &&
                  ` · ${syncStatus.latest_activity.average_watts.toFixed(0)} W`}
              </div>
            )}
          </div>
        )}
        {syncStatus?.status === "failed" && (
          <div className="card error">Strava sync failed: {syncStatus.error}</div>
        )}
        {syncStatus?.status === "completed" && (
          <div className="card muted">
            Synced {syncStatus.activities ?? 0} rides and {syncStatus.routes ?? 0} routes.
            {syncStatus.weather_failures
              ? ` Weather lookup failed for ${syncStatus.weather_failures} ride(s).`
              : ""}
            {syncStatus.stream_failures
              ? ` Strava power data was unavailable for ${syncStatus.stream_failures} ride(s).`
              : ""}
            {!syncStatus.model_trained && " Not enough usable ride data to train recommendations yet."}
          </div>
        )}
        <SummaryCard />
        <PerformanceGainCard metric={gainMetric} />
        <WeeklyPerformanceGainCard metric={gainMetric} setMetric={setGainMetric} />
        <RecommendCard />
        <RoutesCard />
        <TimeseriesCard />
        <HeadwindScatterCard />
      </div>
    </UnitsContext.Provider>
  );
}
