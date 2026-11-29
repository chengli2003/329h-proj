#!/usr/bin/env python3
"""Start or resume the authorized comparison as a hidden independent worker."""
from datetime import datetime
import json
import os
from pathlib import Path
import subprocess

from launch_chat_experiment import process_is_active


def main(frequency=False, low_lr=False, full_grid=False):
    if os.name != 'nt':
        raise RuntimeError('This detached launcher is for Windows')
    workspace = Path(__file__).resolve().parents[1]
    root = workspace / ('data/runs/full_bt_grid_3e4' if full_grid else
                        'data/runs/low_lr_500_comparison' if low_lr else
                        'data/runs/ordinal_frequency_initialization' if frequency else
                        'data/runs/objective_lr_comparison')
    root.mkdir(parents=True, exist_ok=True)
    process_file = root / 'runner_process.json'
    if process_file.exists() and process_is_active(json.loads(process_file.read_text())['pid']):
        raise RuntimeError('Comparison runner is already active')
    summary = root / 'summary.json'
    if summary.exists() and json.loads(summary.read_text())['status'] == 'complete':
        raise RuntimeError('Comparison is complete; refusing to relaunch')
    command = [str(workspace / '.venv/Scripts/python.exe'), '-u',
               'scripts/run_full_bt_grid.py' if full_grid else
               'scripts/run_low_lr_500.py' if low_lr else
               'scripts/run_ordinal_frequency.py' if frequency else 'scripts/run_objective_comparison.py']
    with (root / 'runner.log').open('a', encoding='utf-8') as log:
        child = subprocess.Popen(command, cwd=workspace, stdin=subprocess.DEVNULL,
                                 stdout=log, stderr=subprocess.STDOUT, close_fds=True,
                                 creationflags=(subprocess.CREATE_BREAKAWAY_FROM_JOB |
                                                subprocess.CREATE_NO_WINDOW |
                                                subprocess.CREATE_NEW_PROCESS_GROUP))
    info = {'pid': child.pid, 'started': datetime.now().astimezone().isoformat(),
            'command': command, 'output_dir': str(root), 'validation_only': not full_grid,
            'runtime_environment': {'CUDA_LAUNCH_BLOCKING': os.environ.get('CUDA_LAUNCH_BLOCKING','unset')},
            'mode': 'independent_windows_process'}
    process_file.write_text(json.dumps(info, indent=2) + '\n', encoding='utf-8')
    print(json.dumps(info))


if __name__ == '__main__':
    main()
