"""Prepare issue-time known local calendar features for event_residual."""
from __future__ import annotations
from datetime import date, datetime, timedelta, timezone
from zoneinfo import ZoneInfo, ZoneInfoNotFoundError
import numpy as np

EVENT_FIELDS = {
    'weekend': 'Local Saturday or Sunday.',
    'christmas_day': 'December 25 local civil date, irrespective of observed holiday.',
    'christmas_us_federal_observed': 'US federal employee observed Christmas day: Friday if Dec 25 is Saturday, Monday if Sunday; not necessarily a local or private-sector holiday.',
    'us_federal_holiday_observed': 'Nationwide US federal employee observed holidays, including Christmas; excludes state/local and geographically limited holidays such as Inauguration Day.',
}
CALENDAR_SOURCE = 'https://www.opm.gov/policy-data-oversight/pay-leave/federal-holidays/'


def _nth_weekday(year, month, weekday, nth):
    first=date(year,month,1)
    return first+timedelta(days=(weekday-first.weekday())%7+7*(nth-1))


def _last_weekday(year, month, weekday):
    next_month=date(year+1,1,1) if month==12 else date(year,month+1,1)
    last=next_month-timedelta(days=1)
    return last-timedelta(days=(last.weekday()-weekday)%7)


def _observed(day):
    return day-timedelta(days=1) if day.weekday()==5 else day+timedelta(days=1) if day.weekday()==6 else day


def _us_federal_observed(day, issued):
    days=set()
    for year in (day.year-1, day.year, day.year+1):
        fixed=[date(year,1,1),date(year,7,4),date(year,11,11),date(year,12,25)]
        if year>=2021 and issued>=datetime(2021,6,18,tzinfo=timezone.utc): fixed.append(date(year,6,19))
        days.update(_observed(d) for d in fixed)
        days.update((_nth_weekday(year,2,0,3),_last_weekday(year,5,0),_nth_weekday(year,9,0,1),_nth_weekday(year,10,0,2),_nth_weekday(year,11,3,4)))
        if year>=1986: days.add(_nth_weekday(year,1,0,3))
    return day in days


def prepare_event_groups(ledger, indices, channel_ids, groups, *, fields):
    """Agent-proposed channel/timezone mapping, deterministic known calendar features.

    No external event or timezone assignment is inferred. Mapping is unverified.
    US federal rules are restricted to forecast issues since 1986; callers
    must not apply the US federal observed-day field to non-US jurisdictions.
    """
    if not isinstance(fields,list) or not fields or not all(isinstance(f,str) for f in fields) or len(set(fields))!=len(fields) or any(f not in EVENT_FIELDS for f in fields):
        raise ValueError('fields must be distinct supported event calendar features')
    if len(channel_ids)!=ledger.predictions.shape[1] or len(set(channel_ids))!=len(channel_ids): raise ValueError('channel identities must match ledger')
    if not isinstance(groups,list) or not groups: raise ValueError('at least one channel/timezone group required')
    lookup={n:i for i,n in enumerate(channel_ids)}; used=set(); plans=[]
    for group in groups:
        if not isinstance(group,dict) or set(group)!={'channels','timezone','jurisdiction','mapping_basis'}: raise ValueError('group requires channels, timezone, jurisdiction and mapping_basis')
        names=group['channels']
        if not isinstance(names,list) or not names or not all(isinstance(n,str) for n in names) or len(set(names))!=len(names) or any(n not in lookup or n in used for n in names): raise ValueError('unknown, duplicated or multiply assigned channel')
        if not isinstance(group['mapping_basis'],str) or not group['mapping_basis'].strip(): raise ValueError('mapping_basis required')
        if not isinstance(group['jurisdiction'],str) or not group['jurisdiction'].strip(): raise ValueError('jurisdiction required')
        if any(f in fields for f in ('christmas_us_federal_observed','us_federal_holiday_observed')) and group['jurisdiction'] != 'US': raise ValueError('US federal observed holiday requires jurisdiction US')
        try: zone=ZoneInfo(group['timezone'])
        except (ZoneInfoNotFoundError, TypeError, ValueError): raise ValueError('valid IANA timezone required')
        used.update(names); plans.append((group,zone))
    values={}
    for i in np.unique(np.asarray(indices,dtype=int)):
        issue=ledger.issue_times[i]
        issue_dt=issue.astype('datetime64[us]').astype(object).replace(tzinfo=timezone.utc)
        if issue_dt.year < 1986: raise ValueError('calendar features supported for forecasts issued since 1986')
        a=np.full((len(channel_ids),ledger.horizon,len(fields)),np.nan)
        for group,zone in plans:
            for h in range(ledger.horizon):
                local=(issue_dt+timedelta(seconds=ledger.frequency_seconds*h)).astimezone(zone)
                day=local.date(); actual=day.replace(month=12,day=25); observed=actual
                if actual.weekday()==5: observed=actual-timedelta(days=1)
                elif actual.weekday()==6: observed=actual+timedelta(days=1)
                values_by_field={'weekend':float(day.weekday()>=5), 'christmas_day':float(day==actual), 'christmas_us_federal_observed':float(day==observed), 'us_federal_holiday_observed':float(_us_federal_observed(day,issue_dt))}
                a[[lookup[n] for n in group['channels']],h,:]=[values_by_field[f] for f in fields]
        values[int(issue.astype('int64'))]=a
    return {'values':values,'audit':{'feature':'issue-time local calendar event indicators', 'fields':fields,
        'groups':[g for g,_ in plans],'mapped_channels':sorted(used),'unmapped_channels':[n for n in channel_ids if n not in used],
        'source_url':CALENDAR_SOURCE, 'availability':'recurring fixed-date calendar rules known before each issue; observed federal holiday applies to US federal employees',
        'limitation':'Agent-proposed timezone and jurisdiction mappings are unverified; no live events or local holiday calendars are inferred.'}}
