"""One Claude Code session per task scope, then reuse its pipeline adapters.

The host trigger calls ``ensure_templates`` and, when desired, ``run_templates``.
See docs/COLD_START_TEMPLATES_ZH.md for the input and generated bundle contracts.
"""
from __future__ import annotations

import argparse
import fcntl
import hashlib
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile

ROOT = Path(__file__).resolve().parents[1]
LIBRARY = ROOT / 'my_method_lib'
PROMPT = ROOT / 'prompts/cold_start_templates.txt'


def _json(path):
    return json.loads(Path(path).read_text(encoding='utf-8'))


def _write(path, value):
    path = Path(path)
    tmp = path.with_suffix(path.suffix + '.tmp')
    tmp.write_text(json.dumps(value, ensure_ascii=False, indent=2) + '\n', encoding='utf-8')
    os.replace(tmp, path)


def _digest(path):
    h = hashlib.sha256()
    for item in sorted(Path(path).rglob('*.py')):
        if '__pycache__' not in item.parts:
            h.update(item.relative_to(path).as_posix().encode() + b'\0' + item.read_bytes())
    return h.hexdigest()


def _safe_file(root, name):
    if not isinstance(name, str) or not name or Path(name).is_absolute():
        raise ValueError('entry must be a relative file path')
    path = (root / name).resolve()
    try:
        path.relative_to(root.resolve())
    except ValueError:
        raise ValueError('entry must be inside bundle: ' + name)
    if not path.is_file() or path.suffix != '.py':
        raise ValueError('entry must be a Python file inside bundle: ' + name)
    return path


def _validate(bundle, expected):
    manifest = _json(bundle / 'manifest.json')
    entries = manifest.get('templates')
    if not isinstance(entries, list):
        raise ValueError('manifest templates must be a list')
    names = [x.get('name') for x in entries if isinstance(x, dict)]
    if len(names) != len(entries) or len(set(names)) != len(names) or set(names) != set(expected):
        raise ValueError('manifest must list every pipeline exactly once')
    for item in entries:
        if item.get('status') not in ('ready', 'blocked', 'failed'):
            raise ValueError('invalid template status')
        if not isinstance(item.get('reason'), str):
            raise ValueError('each template needs a reason')
        if item['status'] == 'ready':
            path = _safe_file(bundle, item.get('entry'))
            compile(path.read_bytes(), str(path), 'exec')
            if not isinstance(item.get('validation'), str) or not item['validation'].strip():
                raise ValueError('ready template needs validation evidence')
    return manifest


def ensure_templates(config_path, trigger_path, store, *, claude=None, timeout=1800):
    """Return the immutable bundle for this scope; never automatically retry a call."""
    config_path, trigger_path = Path(config_path).resolve(), Path(trigger_path).resolve()
    config, trigger = _json(config_path), _json(trigger_path)
    if not isinstance(config, dict) or not isinstance(config.get('scope'), dict) or not config['scope']:
        raise ValueError('config.scope must be a nonempty object')
    if not isinstance(trigger, dict) or not isinstance(trigger.get('issue_time'), str):
        raise ValueError('trigger.issue_time is required')
    if timeout <= 0:
        raise ValueError('timeout must be positive')
    # Configuration includes protocol, source paths and runtime contract; the
    # changing trigger is deliberately excluded from the scope key.
    identity = {'config': config, 'library_sha256': _digest(LIBRARY),
                'prompt_sha256': hashlib.sha256(PROMPT.read_bytes()).hexdigest()}
    key = hashlib.sha256(json.dumps(identity, sort_keys=True, ensure_ascii=False,
                                    separators=(',', ':')).encode()).hexdigest()
    store = Path(store).resolve()
    store.mkdir(parents=True, exist_ok=True)
    bundle = store / key
    with (store / (key + '.lock')).open('a') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        if bundle.exists():
            status = _json(bundle / 'status.json')
            if status.get('state') != 'complete':
                raise RuntimeError(f'cold start previously attempted ({status.get("state")}); inspect {bundle}')
            _validate(bundle, status['expected'])
            return bundle
        bundle.mkdir()
        expected = sorted(p.stem for p in (LIBRARY / 'pipeline').glob('*.py')
                          if not p.name.startswith('_') and p.stem != 'timersi_online_residual')
        # TimeRSI online residual has a different entry contract and is still a
        # complete template: include it in the inventory as well.
        if (LIBRARY / 'pipeline/timersi_online_residual.py').exists():
            expected.append('timersi_online_residual')
            expected.sort()
        status = {'state': 'running', 'scope_key': key, 'expected': expected,
                  'first_trigger': trigger['issue_time'], 'identity': identity}
        _write(bundle / 'status.json', status)
        try:
            shutil.copytree(LIBRARY, bundle / 'my_method_lib', ignore=shutil.ignore_patterns('__pycache__', '*.pyc'))
            _write(bundle / 'config.json', config)
            _write(bundle / 'first_trigger.json', trigger)
            from my_method_lib.hyperparameters import TEMPLATE_PARAMETERS
            _write(bundle / 'inventory.json', {'templates': expected,
                                              'parameter_options': TEMPLATE_PARAMETERS})
            prompt = PROMPT.read_text(encoding='utf-8')
            command = [claude or os.environ.get('CLAUDE_CODE_BINARY', 'claude'), '--bare', '--print',
                       '--tools', 'Bash,Read,Write,Edit,Glob,Grep',
                       '--allowedTools', 'Bash,Read,Write,Edit,Glob,Grep',
                       '--setting-sources', '', '--output-format', 'stream-json', '--verbose', '--', prompt]
            with (bundle / 'claude.stdout.log').open('w') as stdout, (bundle / 'claude.stderr.log').open('w') as stderr:
                result = subprocess.run(command, cwd=bundle, stdout=stdout, stderr=stderr,
                                        timeout=timeout, check=False)
            if result.returncode:
                raise RuntimeError(f'Claude Code exited {result.returncode}')
            if _digest(bundle / 'my_method_lib') != identity['library_sha256']:
                raise ValueError('the original template snapshot was modified')
            _validate(bundle, expected)
            status['state'] = 'complete'
            _write(bundle / 'status.json', status)
            return bundle
        except BaseException as exc:
            status.update(state='failed', error=f'{type(exc).__name__}: {exc}')
            _write(bundle / 'status.json', status)
            raise


def run_templates(bundle, trigger_path, output_dir, *, timeout=600):
    """Run every ready adapter once; record failures without invoking an LLM."""
    bundle, trigger_path, output_dir = Path(bundle).resolve(), Path(trigger_path).resolve(), Path(output_dir).resolve()
    status = _json(bundle / 'status.json')
    if status.get('state') != 'complete':
        raise ValueError('bundle is not complete')
    manifest = _validate(bundle, status['expected'])
    trigger = _json(trigger_path)
    if not isinstance(trigger, dict) or not isinstance(trigger.get('issue_time'), str):
        raise ValueError('trigger.issue_time is required')
    if timeout <= 0:
        raise ValueError('timeout must be positive')
    output_dir.mkdir(parents=True, exist_ok=False)
    results = []
    for item in manifest['templates']:
        if item['status'] != 'ready':
            results.append({'name': item['name'], 'status': item['status'], 'reason': item['reason']})
            continue
        folder = output_dir / item['name']
        folder.mkdir()
        try:
            with (folder / 'stdout.log').open('w') as stdout, (folder / 'stderr.log').open('w') as stderr:
                config = _json(bundle / 'config.json')
                python = config.get('integration', {}).get('python', sys.executable)
                env = dict(os.environ, PYTHONPATH=str(bundle) + os.pathsep + os.environ.get('PYTHONPATH', ''))
                proc = subprocess.run([python, str(_safe_file(bundle, item['entry'])),
                                       '--trigger', str(trigger_path), '--output-dir', str(folder)],
                                      cwd=bundle, stdout=stdout, stderr=stderr, timeout=timeout, check=False, env=env)
            results.append({'name': item['name'], 'status': 'complete' if proc.returncode == 0 else 'failed',
                            'exit_code': proc.returncode})
        except subprocess.TimeoutExpired:
            results.append({'name': item['name'], 'status': 'failed', 'reason': 'timeout'})
    _write(output_dir / 'results.json', {'scope_key': status['scope_key'], 'issue_time': trigger['issue_time'], 'templates': results})
    return results


def process_trigger(event, config_path, store, output_dir, *, claude=None, adapt_timeout=1800, run_timeout=600):
    """Consume a normalized online trigger event without entering the Evo loop.

    Additional event fields are passed to every adapter as its runtime payload.
    """
    if not isinstance(event, dict) or not isinstance(event.get('trigger'), bool):
        raise ValueError('event.trigger must be boolean')
    if not event['trigger']:
        return {'status': 'waiting'}
    issue_time = event.get('issue_time') or event.get('cutoff_time')
    if not isinstance(issue_time, str) or not issue_time:
        raise ValueError('trigger requires issue_time or cutoff_time')
    payload = dict(event, issue_time=issue_time)
    with tempfile.TemporaryDirectory(prefix='cold-trigger-') as directory:
        trigger_path = Path(directory) / 'trigger.json'
        _write(trigger_path, payload)
        bundle = ensure_templates(config_path, trigger_path, store, claude=claude, timeout=adapt_timeout)
        results = run_templates(bundle, trigger_path, output_dir, timeout=run_timeout)
    return {'status': 'complete', 'bundle': str(bundle), 'templates': results}


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--config', type=Path, required=True)
    parser.add_argument('--trigger', type=Path, required=True)
    parser.add_argument('--store', type=Path, required=True)
    parser.add_argument('--output-dir', type=Path, required=True)
    parser.add_argument('--claude', help='Claude Code executable')
    parser.add_argument('--adapt-timeout', type=int, default=1800)
    parser.add_argument('--run-timeout', type=int, default=600)
    args = parser.parse_args(argv)
    bundle = ensure_templates(args.config, args.trigger, args.store, claude=args.claude, timeout=args.adapt_timeout)
    run_templates(bundle, args.trigger, args.output_dir, timeout=args.run_timeout)
    print(json.dumps({'bundle': str(bundle), 'results': str(args.output_dir / 'results.json')}))


if __name__ == '__main__':
    main()
