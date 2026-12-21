"""Generate concise, evidence-grounded context profiles for retrieval."""
import json
import math
import os
from pathlib import Path
import subprocess
import sys
import tempfile

PROMPT = Path(__file__).resolve().parents[1] / 'prompts' / 'trigger_profile_generic.txt'


def error_summary(statistics):
    """Select existing matured-error statistics without interpreting the data."""
    features = statistics.get('features', {})
    result = {'window': {k: statistics.get('config', {}).get(k) for k in ('reference', 'recent')},
              'window_unit': 'forecast origins', 'features': {}}
    for name, keys in (('error_change_ratio', ('median', 'valid_channels')),
                       ('affected_channel_fraction', ('value', 'threshold', 'valid_channels')),
                       ('bias_shift', ('median', 'valid_channels'))):
        item = features.get(name)
        if isinstance(item, dict):
            value = item.get(keys[0])
            if isinstance(value, (int, float)) and not isinstance(value, bool) and math.isfinite(value):
                result['features'][name] = {key: item[key] for key in keys if key in item}
    return result


def build_prompt(task_facts, cutoff, horizon_hours, statistics, research_tools=''):
    inputs = {'task_facts': task_facts, 'forecast_cutoff': cutoff,
              'forecast_horizon_hours': horizon_hours, 'recent_error_summary': error_summary(statistics)}
    return (PROMPT.read_text(encoding='utf-8') + '\n\nInputs:\n'
            + json.dumps(inputs, ensure_ascii=False, allow_nan=False)
            + ('\n\nAvailable research tools:\n' + research_tools if research_tools else '') + '\n')


def generate_profile(*, task_facts, cutoff, horizon_hours, statistics, out, trigger,
                     research_tools='', timeout=600, strict_cutoff=False):
    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    env = os.environ.copy()
    for key in ('HTTP_PROXY', 'HTTPS_PROXY', 'ALL_PROXY', 'http_proxy', 'https_proxy', 'all_proxy'):
        env.pop(key, None)
    env['NO_PROXY'] = env['no_proxy'] = '*'
    if env.get('DEEPSEEK_API_KEY'):
        base = env.get('DEEPSEEK_BASE_URL', '').rstrip('/')
        anthropic_base = base.removesuffix('/v1') if base else 'https://api.deepseek.com/anthropic'
        env.update(ANTHROPIC_BASE_URL=anthropic_base, ANTHROPIC_API_KEY=env['DEEPSEEK_API_KEY'], CLAUDE_CODE_DISABLE_NONESSENTIAL_TRAFFIC='1', CLAUDE_CODE_MAX_RETRIES='0')
        env.pop('ANTHROPIC_AUTH_TOKEN', None)
    if not env.get('DEEPSEEK_API_KEY'):
        raise RuntimeError('DEEPSEEK_API_KEY is required for profile web search')
    env['ENABLE_TOOL_SEARCH'] = 'false'
    env['PROFILE_SEARCH_CUTOFF'] = cutoff if strict_cutoff else ''
    env['PROFILE_SEARCH_AUDIT'] = str((out / (trigger + '.search_audit.jsonl')).resolve())
    model = env.get('TIMERSI_EIA_DEEPSEEK_MODEL', env.get('DEEPSEEK_MODEL', 'deepseek-chat')) if env.get('DEEPSEEK_API_KEY') else env.get('CLAUDE_MODEL', 'sonnet')
    prompt = build_prompt(task_facts, cutoff, horizon_hours, statistics, research_tools)
    (out / (trigger + '.prompt.txt')).write_text(prompt, encoding='utf-8')
    search_tool = 'mcp__profile-search__web_search'
    mcp_config = json.dumps({'mcpServers': {'profile-search': {'command': sys.executable,
        'args': [str(Path(__file__).with_name('profile_search_mcp.py').resolve())]}}})
    cmd = [env.get('CLAUDE_CODE_BINARY', 'claude'), '--bare', '--print', '--model', model,
           '--tools', search_tool, '--allowedTools', search_tool, '--mcp-config', mcp_config,
           '--strict-mcp-config', '--max-turns', '10', '--output-format', 'stream-json', '--verbose', '--setting-sources', '', '--', prompt]
    with tempfile.TemporaryDirectory(prefix='eia-profile-') as cwd:
        proc = subprocess.run(cmd, cwd=cwd, env=env, capture_output=True, text=True, timeout=timeout)
        events = [json.loads(x) for x in proc.stdout.splitlines() if x.strip()]
        prior = [e for e in events if e.get('type') == 'result']
        if prior and prior[-1].get('subtype') == 'error_max_turns':
            resume = [env.get('CLAUDE_CODE_BINARY', 'claude'), '--bare', '--print', '--resume', prior[-1]['session_id'], '--model', model, '--tools', '', '--output-format', 'stream-json', '--verbose', '--setting-sources', '', '--', 'Finish now with the requested concise paragraph using the information already gathered.']
            proc = subprocess.run(resume, cwd=cwd, env=env, capture_output=True, text=True, timeout=90)
            events += [json.loads(x) for x in proc.stdout.splitlines() if x.strip()]
    trace = out / (trigger + '.trace.json')
    trace.write_text(json.dumps(events, ensure_ascii=False, indent=2) + '\n')
    calls = [b for e in events if e.get('type') == 'assistant' for b in e.get('message', {}).get('content', []) if b.get('type') == 'tool_use' and b.get('name') == search_tool]
    results = [e for e in events if e.get('type') == 'result']
    search_ids = {b.get('id') for b in calls if b.get('id')}
    successful_searches = [b for e in events if e.get('type') == 'user'
                           for b in e.get('message', {}).get('content', [])
                           if isinstance(b, dict) and b.get('type') == 'tool_result'
                           and b.get('tool_use_id') in search_ids and not b.get('is_error')]
    if proc.returncode or not successful_searches or not results or results[-1].get('subtype') != 'success' or results[-1].get('is_error'):
        raise RuntimeError('Claude failed; see trace ' + str(trace) + ': ' + proc.stderr[-500:])
    profile = results[-1]['result'].strip()
    if not profile:
        raise ValueError('empty Claude profile; see ' + str(trace))
    return profile, model, trace
