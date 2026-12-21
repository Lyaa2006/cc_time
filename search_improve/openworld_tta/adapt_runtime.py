"""Timestamped calendar and archived-weather covariate tools."""
from __future__ import annotations

import time
import json
from dataclasses import dataclass
from datetime import datetime, timedelta, timezone
from typing import Any, Mapping, Sequence
from urllib.parse import urlencode
from urllib.request import urlopen
from urllib.error import URLError

UTC = timezone.utc


@dataclass(frozen=True)
class StructuredRecord:
    tool: str
    source_url: str
    published_at: datetime
    available_at: datetime
    observed_at: datetime
    fields: Mapping[str, Any]

    def __post_init__(self) -> None:
        for value in (self.published_at, self.available_at, self.observed_at):
            if value.tzinfo is None:
                raise ValueError("structured records require timezone-aware timestamps")


def parse_time(value: str) -> datetime:
    parsed = datetime.fromisoformat(str(value).replace("Z", "+00:00"))
    if parsed.tzinfo is None:
        raise ValueError("timestamps must include a timezone")
    return parsed.astimezone(UTC)


def _read_json_with_retry(url: str, *, attempts: int = 3, wait_seconds: float = 5.0) -> Any:
    """Fetch a small HTTPS JSON payload with bounded retry and backoff."""
    if attempts < 1 or wait_seconds < 0:
        raise ValueError("attempts must be positive and wait_seconds non-negative")
    last_error: Exception | None = None
    for number in range(attempts):
        try:
            return json.loads(urlopen(url, timeout=30).read().decode("utf-8"))
        except (URLError, TimeoutError, OSError, json.JSONDecodeError) as exc:
            last_error = exc
            if number + 1 < attempts:
                time.sleep(wait_seconds * (number + 1))
    raise RuntimeError("HTTPS JSON retrieval failed after " + str(attempts) + " attempts: " + str(last_error))


def _valid_times(inputs: Mapping[str, Any], *, as_of: datetime, default_steps: int) -> list[datetime]:
    raw = inputs.get("valid_times")
    if isinstance(raw, list) and raw:
        return [parse_time(str(item)) for item in raw]
    step_seconds = int(inputs.get("step_seconds", 3600))
    steps = int(inputs.get("horizon_steps", default_steps))
    if steps < 1 or steps > 2048 or step_seconds < 1:
        raise ValueError("invalid Adapt horizon_steps or step_seconds")
    return [as_of + timedelta(seconds=step_seconds * index) for index in range(steps)]


class OpenMeteoPreviousRunsTool:
    """Retrieve timestamped, fixed-lead weather forecasts for any geography."""

    name = "open_meteo_previous_runs"
    endpoint = "https://previous-runs-api.open-meteo.com/v1/forecast"
    def __init__(self, *, default_horizon_steps: int = 24, lead_hours: int = 48,
                 retry_attempts: int = 3, retry_wait_seconds: float = 5.0, model: str = 'gfs_seamless') -> None:
        if model not in ('gfs_seamless', 'jma_gsm'): raise ValueError('unsupported archived forecast model')
        self.default_horizon_steps, self.lead_hours = default_horizon_steps, lead_hours
        self.retry_attempts, self.retry_wait_seconds = retry_attempts, retry_wait_seconds
        self.model = model

    def fetch(self, *, query: str, inputs: Mapping[str, Any], as_of: datetime) -> Sequence[StructuredRecord]:
        del query
        try:
            latitude, longitude = float(inputs["latitude"]), float(inputs["longitude"])
        except (KeyError, TypeError, ValueError) as exc:
            raise ValueError("open_meteo_previous_runs requires numeric latitude and longitude") from exc
        valid = _valid_times(inputs, as_of=as_of, default_steps=self.default_horizon_steps)
        start, end = min(valid).date().isoformat(), max(valid).date().isoformat()
        supported = {"temperature_2m", "relative_humidity_2m", "precipitation", "rain", "snowfall",
                     "wind_speed_10m", "wind_direction_10m", "cloud_cover", "apparent_temperature", "weather_code"}
        requested_fields = inputs.get("hourly", [])
        fields = tuple(str(item) for item in requested_fields if str(item) in supported)
        if not fields:
            fields = tuple(sorted(supported))
        suffix = "_previous_day2" if self.lead_hours == 48 else "_previous_day1"
        requested = ",".join(field + suffix for field in fields)
        url = self.endpoint + "?" + urlencode({"latitude": latitude, "longitude": longitude,
            "start_date": start, "end_date": end, "hourly": requested, "models": self.model, "timezone": "GMT"})
        payload = _read_json_with_retry(url, attempts=self.retry_attempts, wait_seconds=self.retry_wait_seconds)
        hourly = payload.get("hourly", {})
        timestamps = hourly.get("time", [])
        table = {parse_time(str(item) + "+00:00"): index for index, item in enumerate(timestamps)}
        records: list[StructuredRecord] = []
        for valid_at in valid:
            index = table.get(valid_at)
            if index is None:
                continue
            values = {field: hourly.get(field + suffix, [None] * len(timestamps))[index] for field in fields}
            if any(value is None for value in values.values()):
                continue
            available = valid_at - timedelta(hours=self.lead_hours)
            records.append(StructuredRecord(tool=self.name, source_url=url, published_at=available,
                available_at=available, observed_at=available, fields={**values, "time": valid_at.isoformat(),
                "timestamp": valid_at.isoformat(), "valid_at": valid_at.isoformat(),
                "temporal_role": "forecast", "availability_basis": "Open-Meteo archived " + self.model + " fixed lead " + str(self.lead_hours) + "h"}))
        return records


class CalendarTool:
    """Materialize known-future clock features for any timezone-aware task."""

    name = "calendar"
    def __init__(self, *, default_horizon_steps: int = 24) -> None:
        self.default_horizon_steps = default_horizon_steps

    def fetch(self, *, query: str, inputs: Mapping[str, Any], as_of: datetime) -> Sequence[StructuredRecord]:
        del query
        valid = _valid_times(inputs, as_of=as_of, default_steps=self.default_horizon_steps)
        source = "https://www.timeanddate.com/calendar/"
        records = []
        for valid_at in valid:
            records.append(StructuredRecord(tool=self.name, source_url=source,
                published_at=datetime(2000, 1, 1, tzinfo=UTC), available_at=datetime(2000, 1, 1, tzinfo=UTC),
                observed_at=as_of, fields={"timestamp": valid_at.isoformat(), "time": valid_at.isoformat(),
                "valid_at": valid_at.isoformat(), "hour": valid_at.hour, "hour_of_day": valid_at.hour,
                "day_of_week": valid_at.weekday(), "is_weekend": int(valid_at.weekday() >= 5),
                "is_holiday": 0, "holiday_name": "", "day_of_year": valid_at.timetuple().tm_yday,
                "temporal_role": "calendar", "availability_basis": "deterministic civil calendar"}))
        return records
