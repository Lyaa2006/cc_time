"""Freeze a dedicated systemd user scope without job-control side effects."""
from contextlib import contextmanager
from pathlib import Path
import time


def _cgroup2_mount():
    for line in Path('/proc/mounts').read_text().splitlines():
        fields = line.split()
        if len(fields) >= 3 and fields[2] == 'cgroup2':
            return Path(fields[1].replace('\\040', ' '))
    raise RuntimeError('cgroup v2 is required for consistent snapshots')


def _scope_dir(pid, unit, timeout):
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        try:
            entries = Path(f'/proc/{pid}/cgroup').read_text().splitlines()
        except FileNotFoundError:
            raise RuntimeError('agent launcher exited before scope was ready')
        for entry in entries:
            if entry.startswith('0::'):
                group = entry[3:]
                if Path(group).name == unit + '.scope':
                    root = _cgroup2_mount().resolve()
                    scope = (root / group.lstrip('/')).resolve()
                    if not scope.is_relative_to(root):
                        raise RuntimeError('invalid scope path')
                    return scope
        time.sleep(.01)
    raise RuntimeError('dedicated agent scope was not established')


@contextmanager
def frozen_scope(pid, unit, timeout=5):
    """Freeze the whole scope and thaw it even if snapshotting fails."""
    scope = _scope_dir(pid, unit, timeout)
    control = scope / 'cgroup.freeze'
    events = scope / 'cgroup.events'
    requested = False
    try:
        control.write_text('1')
        requested = True
        deadline = time.monotonic() + timeout
        while True:
            state = dict(line.split() for line in events.read_text().splitlines())
            if state.get('frozen') == '1':
                if state.get('populated') != '1':
                    raise RuntimeError('agent scope became empty')
                break
            if time.monotonic() >= deadline:
                raise TimeoutError('agent scope failed to freeze')
            time.sleep(.01)
        yield
    finally:
        if requested:
            try:
                control.write_text('0')
            except FileNotFoundError:
                pass  # The scope disappeared because the agent exited.


def preflight_scope():
    """Fail before a paid agent session if a writable freezer is unavailable."""
    import subprocess
    import uuid
    unit = 'dsh-preflight-' + uuid.uuid4().hex
    process = subprocess.Popen(['systemd-run', '--user', '--scope', '--quiet',
                                '--unit=' + unit, '/bin/sleep', '15'],
                               stdout=subprocess.DEVNULL, stderr=subprocess.PIPE)
    try:
        with frozen_scope(process.pid, unit):
            pass
    except Exception as exc:
        raise RuntimeError('cannot establish a freezable systemd user scope') from exc
    finally:
        if process.poll() is None:
            process.terminate()
        try:
            process.wait(timeout=5)
        except subprocess.TimeoutExpired:
            process.kill(); process.wait()
        process.stderr.close()
