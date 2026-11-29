#!/usr/bin/env python3
"""Launch the authorized Windows GPU sweep independently of a tool job.

Check for an existing training process before calling this launcher. Status and
errors remain in data/runs/lora_improvements_accuracy; the sweep handles resume.
"""
from datetime import datetime
import json
import os
from pathlib import Path
import subprocess

from run_lora_improvements import DEFAULT_ROOT


def main():
    if os.name != 'nt':
        raise RuntimeError('This launcher is for Windows')
    workspace = Path(__file__).resolve().parents[1]
    root = workspace / DEFAULT_ROOT
    root.mkdir(parents=True, exist_ok=True)
    stdout = root / 'runner_stdout.log'
    stderr = root / 'runner_stderr.log'
    flags = (subprocess.CREATE_BREAKAWAY_FROM_JOB | subprocess.CREATE_NO_WINDOW
             | subprocess.CREATE_NEW_PROCESS_GROUP)
    with stdout.open('a', encoding='utf-8') as out, stderr.open('a', encoding='utf-8') as err:
        process = subprocess.Popen(
            [str(workspace / '.venv/Scripts/python.exe'), '-u', 'scripts/run_lora_improvements.py'],
            cwd=workspace, stdin=subprocess.DEVNULL, stdout=out, stderr=err,
            creationflags=flags, close_fds=True)
    info = {'pid': process.pid, 'script': 'scripts/run_lora_improvements.py',
            'stdout': str(stdout), 'stderr': str(stderr),
            'started': datetime.now().astimezone().isoformat(), 'mode': 'independent_windows_process'}
    (root / 'runner_process.json').write_text(json.dumps(info, indent=2)+'\n', encoding='utf-8')
    print(json.dumps(info))


if __name__ == '__main__':
    main()
