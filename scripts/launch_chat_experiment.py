#!/usr/bin/env python3
"""Launch the fixed native-chat, 2048-token validation-only BT experiment.

Verify there is no active training process before launching. The Windows worker
is independent of the tool job; all training settings and logs stay local.
"""
from datetime import datetime
import json
import os
from pathlib import Path
import subprocess


def process_is_active(pid):
    """Query Windows process status without sending signals or terminating it."""
    import ctypes
    from ctypes import wintypes
    kernel = ctypes.WinDLL('kernel32', use_last_error=True)
    kernel.OpenProcess.argtypes = [wintypes.DWORD, wintypes.BOOL, wintypes.DWORD]
    kernel.OpenProcess.restype = wintypes.HANDLE
    kernel.GetExitCodeProcess.argtypes = [wintypes.HANDLE, ctypes.POINTER(wintypes.DWORD)]
    kernel.GetExitCodeProcess.restype = wintypes.BOOL
    kernel.CloseHandle.argtypes = [wintypes.HANDLE]
    handle = kernel.OpenProcess(0x1000, False, pid)  # PROCESS_QUERY_LIMITED_INFORMATION
    if not handle:
        error = ctypes.get_last_error()
        if error == 87:  # no process with this PID
            return False
        if error == 5:  # access denied: conservatively refuse another launch
            return True
        raise ctypes.WinError(error)
    try:
        code = wintypes.DWORD()
        if not kernel.GetExitCodeProcess(handle, ctypes.byref(code)):
            raise ctypes.WinError(ctypes.get_last_error())
        return code.value == 259  # STILL_ACTIVE
    finally:
        kernel.CloseHandle(handle)


def main(untruncated=False):
    if os.name != 'nt':
        raise RuntimeError('This launcher is for Windows')
    workspace = Path(__file__).resolve().parents[1]
    relative_output = Path('data/runs') / ('qwen_chat_untruncated_budget4000_seed0' if untruncated
                                         else 'qwen_chat_2048_budget4000_seed0')
    output = workspace / relative_output
    if (output/'metrics.json').exists():
        raise RuntimeError('This experiment is already complete; refusing to overwrite it')
    if (output/'process.json').exists():
        old_pid = json.loads((output/'process.json').read_text())['pid']
        if process_is_active(old_pid):
            raise RuntimeError(f'Prior launcher PID {old_pid} is active; check before restarting')
    command = [str(workspace/'.venv/Scripts/python.exe'), '-u', 'scripts/train_lora_bt.py',
               '--input-format', 'qwen-chat', '--truncation-policy', 'none' if untruncated else 'preserve-response',
               '--targets', 'broad', '--rank', '8', '--learning-rate', '3e-4',
               '--epochs', '2', '--max-length', '8192' if untruncated else '2048', '--microbatch', '2',
               '--accumulation', '16', '--eval-steps', '50', '--validation-only',
               '--output-dir', str(relative_output)]
    if (output/'last.pt').exists():
        command.append('--resume')
    elif (output/'progress.jsonl').exists():
        raise RuntimeError('Interrupted run has no checkpoint; choose a fresh output directory')
    output.mkdir(parents=True, exist_ok=True)
    with (output/'console.log').open('a', encoding='utf-8') as log:
        child = subprocess.Popen(command, cwd=workspace, stdin=subprocess.DEVNULL,
                                 stdout=log, stderr=subprocess.STDOUT, close_fds=True,
                                 creationflags=(subprocess.CREATE_BREAKAWAY_FROM_JOB
                                                | subprocess.CREATE_NO_WINDOW
                                                | subprocess.CREATE_NEW_PROCESS_GROUP))
    info = {'pid':child.pid, 'started':datetime.now().astimezone().isoformat(),
            'command':command, 'output_dir':str(output), 'validation_only':True,
            'budget':4000, 'seed':0, 'loss_alpha':0,
            'mode':'independent_windows_process'}
    (output/'process.json').write_text(json.dumps(info, indent=2)+'\n', encoding='utf-8')
    print(json.dumps(info))


if __name__ == '__main__':
    main()
