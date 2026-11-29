#!/usr/bin/env python3
"""Read sweep progress without importing training libraries or using the GPU."""
import json
import time

from run_lora_improvements import DEFAULT_ROOT


def read_json(path, fallback):
    try:
        return json.loads(path.read_text(encoding='utf-8-sig'))
    except (FileNotFoundError, json.JSONDecodeError):
        return fallback


def status(root=DEFAULT_ROOT):
    summary = read_json(root / 'summary.json', {})
    current = None
    stdout = root / 'runner_stdout.log'
    if stdout.exists():
        for line in stdout.read_text(encoding='utf-8', errors='replace').splitlines():
            try:
                event = json.loads(line)
                if isinstance(event, dict):
                    current = event.get('starting', event.get('run', current))
            except json.JSONDecodeError:
                pass
    progress, age = {}, None
    if current:
        path = root / current / 'progress.jsonl'
        if path.exists():
            for line in path.read_text(encoding='utf-8').splitlines():
                try:
                    progress = json.loads(line)
                except json.JSONDecodeError:
                    pass
            age = time.time() - path.stat().st_mtime
    stderr = root / 'runner_stderr.log'
    return {'status': summary.get('status', 'starting'), 'current': current,
            'progress': progress, 'seconds_since_progress': age,
            'completed': len(summary.get('completed_trials', [])),
            'selected': summary.get('selected'),
            'error_tail': stderr.read_text(encoding='utf-8', errors='replace')[-3000:] if stderr.exists() else ''}


if __name__ == '__main__':
    print(json.dumps(status()))
