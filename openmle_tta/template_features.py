"""Issue-time feature providers for the template agent (no future observations)."""
from __future__ import annotations
from datetime import timedelta, timezone
import numpy as np
from search_improve.openworld_tta.adapt_runtime import OpenMeteoPreviousRunsTool

WEATHER_FIELD_UNITS = {'temperature_2m':'C', 'apparent_temperature':'C', 'precipitation':'mm', 'rain':'mm', 'snowfall':'cm', 'relative_humidity_2m':'%', 'wind_speed_10m':'km/h', 'cloud_cover':'%'}
WEATHER_MODELS = {'gfs_seamless':'GFS; temperature archive extends back to March 2021; other coverage varies',
                  'jma_gsm':'JMA GSM; some archived fields extend back to 2018; coverage varies'}

def validate_weather_fields(fields):
    if not isinstance(fields, list) or not fields or len(fields) != len(set(fields)) or any(f not in WEATHER_FIELD_UNITS for f in fields):
        raise ValueError('weather fields must be distinct supported continuous variables: ' + ', '.join(WEATHER_FIELD_UNITS))
    return fields


def calendar(times, leads):
    times = np.asarray(times, dtype='datetime64[ns]')
    valid = times[:, None] + np.arange(leads)[None, :] * np.timedelta64(1, 'h')
    day = valid.astype('datetime64[D]').astype(int)
    hour = (valid.astype('datetime64[h]').astype(int) % 24)
    # 1970-01-01 was Thursday; Saturday/Sunday are 5/6 in Monday-zero convention.
    weekday = (day + 3) % 7
    return np.stack((np.sin(2*np.pi*hour/24), np.cos(2*np.pi*hour/24),
                     np.sin(2*np.pi*weekday/7), np.cos(2*np.pi*weekday/7)), axis=-1)


def forecast_state(p):
    # Each row derives exclusively from that origin's issued base forecast.
    return np.stack((np.mean(p, axis=-1), np.std(p, axis=-1),
                     np.max(p, axis=-1)-np.min(p, axis=-1)), axis=-1)


def enrich(data, ledger, ids, j, template, weather=None, events=None):
    times = ledger.issue_times
    channels, leads = ledger.predictions[j].shape
    if template == 'state_analogue':
        data.update(past_states=forecast_state(ledger.predictions[ids]), current_state=forecast_state(ledger.predictions[j]))
        return {'feature': 'issued forecast mean, standard deviation and range'}
    if template == 'neighbor_residual':
        # Use only forecasts issued before this origin; no outcomes or external geography.
        x = ledger.predictions[ids].mean(axis=-1)
        centered = x - x.mean(axis=0)
        norm = np.linalg.norm(centered, axis=0)
        denom = norm[:, None] * norm[None, :]
        weights = np.divide(centered.T @ centered, denom, out=np.zeros_like(denom), where=denom > 0)
        weights = np.maximum(weights, 0); np.fill_diagonal(weights, 0)
        data.update(neighbor_weights=weights, graph_available_at=times[j])
        return {'feature': 'nonnegative correlations of earlier issued forecast means', 'geographic_graph': False}
    if template in ('conditional_ridge', 'nonlinear_residual'):
        h = calendar(times[ids], leads); current = calendar(times[j:j+1], leads)[0]
        data.update(past_features=np.broadcast_to(h[:, None], (len(ids), channels, leads, h.shape[-1])),
                    current_features=np.broadcast_to(current[None], (channels, leads, current.shape[-1])))
        return {'feature': 'UTC target-hour and weekday sine/cosine; known at issue'}
    if template == 'event_residual':
        if events is None: raise ValueError('events not prepared: call prepare_events with fields and channel/timezone mappings')
        rows=[events['values'].get(int(t.astype('int64'))) for t in times[ids]]
        current=events['values'].get(int(times[j].astype('int64')))
        if current is None or any(row is None for row in rows): raise ValueError('event features lack one or more issue times')
        data.update(past_events=np.stack(rows), current_events=current,
                    past_issue_times=times[ids], past_events_available_at=times[ids], current_events_available_at=times[j])
        return events['audit']
    if template == 'weather_residual':
        if weather is None:
            raise ValueError('weather not prepared: call prepare_weather first with a location and provenance')
        rows = [weather['values'].get(int(t.astype('int64'))) for t in times[ids]]
        current = weather['values'].get(int(times[j].astype('int64')))
        if current is None or any(v is None for v in rows):
            raise ValueError('weather archive lacks one or more issue times')
        data.update(past_weather=np.stack(rows), current_weather=current,
                    past_issue_times=times[ids], past_weather_available_at=times[ids], current_weather_available_at=times[j])
        return weather['audit']
    return {}


def prepare_weather(ledger, indices, latitude, longitude, location_description, *, fields, models=None, delay_hours=6, client=None):
    """Fetch 48h-lead archive for one explicitly labeled geographic proxy.

    Availability is model lead plus assumed publication delay, not verified release time.
    The caller/model must not claim the point represents each authority's territory.
    """
    requested_fields = validate_weather_fields(fields)
    lat, lon = float(latitude), float(longitude)
    if not (-90 <= lat <= 90 and -180 <= lon <= 180) or not isinstance(location_description, str) or not location_description.strip():
        raise ValueError('valid coordinates and a location description are required')
    if not 0 <= delay_hours <= 24:
        raise ValueError('publication delay must be between 0 and 24 hours')
    indices = np.unique(indices)
    issues = ledger.issue_times[indices]
    valid = sorted({np.datetime_as_string(t + np.timedelta64(h, 'h'), unit='s') + 'Z' for t in issues for h in range(ledger.horizon)})
    first = issues[0].astype('datetime64[us]').astype(object).replace(tzinfo=timezone.utc)
    lookups = {}
    source_urls = {}
    source_models = {}
    models = ['gfs_seamless'] if models is None else models
    if not isinstance(models,list) or not models or not all(isinstance(m,str) and m in WEATHER_MODELS for m in models) or len(models)!=len(set(models)):
        raise ValueError('models must be distinct supported archived forecast models')
    # One request for all fields when the first model covers the full window.
    # Fall back to the existing per-field/model path on partial coverage.
    if len(requested_fields) > 1:
        model = 'provided_client' if client is not None else models[0]
        provider = client if client is not None else OpenMeteoPreviousRunsTool(lead_hours=48, retry_attempts=1, model=model)
        try:
            records = provider.fetch(query='', inputs={'latitude':lat, 'longitude':lon,
                                     'hourly':list(requested_fields), 'valid_times':valid}, as_of=first)
            lookup = {int(np.datetime64(r.fields['valid_at'].replace('+00:00', ''), 'ns').astype('int64')): r for r in records}
            for field in requested_fields:
                if all((r := lookup.get(int((issue + np.timedelta64(h, 'h')).astype('int64')))) is not None
                       and r.available_at + timedelta(hours=delay_hours) <= issue.astype('datetime64[us]').astype(object).replace(tzinfo=timezone.utc)
                       and np.isfinite(float(r.fields[field])) for issue in issues for h in range(ledger.horizon)):
                    lookups[field] = lookup
                    source_urls[field] = records[0].source_url
                    source_models[field] = model
        except (Exception):
            pass
    for field in requested_fields:
        if field in lookups:
            continue
        for model in (['provided_client'] if client is not None else models):
            provider = client if client is not None else OpenMeteoPreviousRunsTool(lead_hours=48, retry_attempts=1, model=model)
            try:
                records = provider.fetch(query='', inputs={'latitude':lat, 'longitude':lon,
                                   'hourly':[field], 'valid_times':valid}, as_of=first)
            except Exception:
                continue
            lookup = {int(np.datetime64(r.fields['valid_at'].replace('+00:00', ''), 'ns').astype('int64')): r for r in records}
            usable = True
            for issue in issues:
                issue_dt = issue.astype('datetime64[us]').astype(object).replace(tzinfo=timezone.utc)
                for h in range(ledger.horizon):
                    record = lookup.get(int((issue + np.timedelta64(h, 'h')).astype('int64')))
                    try:
                        ok = record is not None and record.available_at + timedelta(hours=delay_hours) <= issue_dt and np.isfinite(float(record.fields[field]))
                    except (KeyError, TypeError, ValueError):
                        ok = False
                    if not ok: usable = False; break
                if not usable: break
            if usable:
                lookups[field] = lookup
                if records: source_urls[field] = records[0].source_url
                source_models[field] = model
                break
    fields = tuple(lookups)
    if not fields:
        raise ValueError('archived weather is missing or not available by the corresponding issue time')
    result = {}
    for issue in issues:
        rows = []
        for h in range(ledger.horizon):
            valid_ns = int((issue + np.timedelta64(h, 'h')).astype('int64'))
            rows.append([float(lookups[field][valid_ns].fields[field]) for field in fields])
        result[int(issue.astype('int64'))] = np.asarray(rows)
    return {'values':result, 'audit':{'feature':'archived weather forecast', 'fields': list(fields), 'unavailable_fields': [f for f in requested_fields if f not in fields], 'source':'Open-Meteo previous runs', 'source_models':source_models,
            'latitude':lat, 'longitude':lon, 'location_description':location_description,
            'spatial_scope':'single location broadcast to all channels; unverified proxy, not authority-specific',
            'lead_hours':48, 'assumed_publication_delay_hours':delay_hours,
            'availability':'fixed-lead assumption; provider publication time not independently verified',
            'source_urls':source_urls}}


def prepare_weather_groups(ledger, indices, channel_ids, groups, *, fields, models=None, client=None):
    """Fetch one weather point per group of named channels; unmapped channels stay unchanged."""
    requested_fields = validate_weather_fields(fields)
    if len(channel_ids) != ledger.predictions.shape[1] or len(set(channel_ids)) != len(channel_ids):
        raise ValueError('channel identities must be unique and match ledger order')
    if not isinstance(groups, list) or not 1 <= len(groups) <= len(channel_ids):
        raise ValueError('provide between one and channel-count weather groups')
    lookup = {name:i for i, name in enumerate(channel_ids)}
    used = set(); plans = []
    for group in groups:
        if not isinstance(group, dict) or set(group) != {'channels','latitude','longitude','location_description','mapping_basis'}:
            raise ValueError('each group needs channels, latitude, longitude, location_description and mapping_basis')
        names = group['channels']
        if not isinstance(names, list) or not names or not all(isinstance(x, str) for x in names):
            raise ValueError('channels must be a nonempty list of channel IDs')
        if len(set(names)) != len(names) or any(x not in lookup or x in used for x in names):
            unknown = sorted(set(names) - set(lookup))
            raise ValueError(f'unknown, duplicated, or multiply assigned channel; unknown={unknown}; valid channel IDs={channel_ids}')
        if not isinstance(group['mapping_basis'], str) or not group['mapping_basis'].strip():
            raise ValueError('mapping_basis is required and is recorded as an unverified agent claim')
        used.update(names); plans.append(group)
    result = {}; audits = []; prepared = []
    for plan in plans:
        item = prepare_weather(ledger, indices, plan['latitude'], plan['longitude'], plan['location_description'], fields=requested_fields, models=models, client=client)
        prepared.append((plan, item))
    fields = [f for f in requested_fields if all(f in item['audit']['fields'] for _, item in prepared)]
    if not fields: raise ValueError('no common archived weather features across mapped groups')
    for plan, item in prepared:
        selected = [item['audit']['fields'].index(f) for f in fields]
        for t, point in item['values'].items():
            if t not in result:
                result[t] = np.full((len(channel_ids), ledger.horizon, len(fields)), np.nan)
            result[t][[lookup[n] for n in plan['channels']]] = point[:, selected]
        audits.append({**item['audit'], 'channels':plan['channels'], 'mapping_basis':plan['mapping_basis'],
                       'spatial_scope':'one proxy location for listed channels; mapping basis is unverified'})
    return {'values':result, 'audit':{'feature':'archived weather forecast by channel group', 'fields':fields, 'requested_fields':requested_fields, 'unavailable_fields':[f for f in requested_fields if f not in fields],
            'groups':audits, 'mapped_channels':sorted(used),
            'unmapped_channels':[x for x in channel_ids if x not in used],
            'limitation':'Agent-proposed mapping and publication-time assumptions require verification; unmapped channels receive no weather correction.'}}
