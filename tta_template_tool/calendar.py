"""Calendar phase construction from caller-supplied, issue-time-known facts."""
from __future__ import annotations

from datetime import datetime, timezone
from zoneinfo import ZoneInfo
import numpy as np


def _instant(value, name):
    if isinstance(value, str):
        try:
            value = datetime.fromisoformat(value.replace('Z', '+00:00'))
        except ValueError as exc:
            raise ValueError(f'{name} must be an ISO timestamp with timezone') from exc
    if not isinstance(value, datetime) or value.tzinfo is None or value.utcoffset() is None:
        raise ValueError(f'{name} must be a timezone-aware datetime')
    return value.astimezone(timezone.utc)


def build_calendar_phases(*, issued_at, valid_times, timezones, components,
                          hemispheres=None, holiday_calendars=None):
    """Return [channel, lead] calendar labels known at one forecast issue.

    `valid_times` are timezone-aware instants for the forecast targets, not
    observed target values. `timezones` has one IANA name per channel.
    `components` selects weekday, weekend, hour, season, and/or holiday.
    Seasons are meteorological; supply north/south for every channel.

    For holiday, supply one mapping per channel from ISO local dates to
    {'label': str, 'available_at': timezone-aware timestamp}. Include explicit
    non-holiday dates. Missing or not-yet-available entries yield None, never
    an inferred non-holiday. Caller is responsible for source provenance and
    truthful historical availability timestamps.
    """
    issued = _instant(issued_at, 'issued_at')
    times = [_instant(t, 'valid_time') for t in valid_times]
    if not times or not timezones:
        raise ValueError('valid_times and timezones must be nonempty')
    if any(t < issued for t in times):
        raise ValueError('valid_times must be at or after issued_at')
    parts = tuple(components)
    allowed = {'weekday', 'weekend', 'hour', 'season', 'holiday'}
    if not parts or len(set(parts)) != len(parts) or any(p not in allowed for p in parts):
        raise ValueError('components must be distinct supported calendar components')
    channels = len(timezones)
    zones = [ZoneInfo(name) for name in timezones]
    if 'season' in parts and (hemispheres is None or len(hemispheres) != channels or
                              any(h not in ('north', 'south') for h in hemispheres)):
        raise ValueError('season requires north/south hemisphere for each channel')
    if 'holiday' in parts and (holiday_calendars is None or len(holiday_calendars) != channels):
        raise ValueError('holiday requires one explicit calendar per channel')
    result = np.empty((channels, len(times)), dtype=object)
    for c, zone in enumerate(zones):
        for lead, instant in enumerate(times):
            local = instant.astimezone(zone)
            labels = []
            for part in parts:
                if part == 'weekday': value = str(local.weekday())
                elif part == 'weekend': value = 'weekend' if local.weekday() >= 5 else 'weekday'
                elif part == 'hour': value = str(local.hour)
                elif part == 'season':
                    season = ((local.month % 12) // 3 + (2 if hemispheres[c] == 'south' else 0)) % 4
                    value = ('winter', 'spring', 'summer', 'autumn')[season]
                else:
                    entry = holiday_calendars[c].get(local.date().isoformat())
                    if entry is None:
                        labels = None; break
                    if not isinstance(entry, dict) or not isinstance(entry.get('label'), str) or not entry['label']:
                        raise ValueError('holiday entries require a nonempty label and available_at')
                    if _instant(entry.get('available_at'), 'holiday available_at') > issued:
                        labels = None; break
                    value = entry['label']
                labels.append(f'{part}={value}')
            result[c, lead] = None if labels is None else '|'.join(labels)
    return result
