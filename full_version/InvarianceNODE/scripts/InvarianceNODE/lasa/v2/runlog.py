"""Tiny terminal-command logger.

Wraps any command and appends to `run.log` (in whatever directory you run it
from): timestamp, cwd, the full command line, exit code, and optionally the
captured stdout/stderr stream.

Usage:
    python runlog.py python train_inline.py --shape Sshape ...
    python runlog.py python validate.py --shape Sshape ...
    python runlog.py --tee python train_inline.py ...   # also dump output
                                                         # to log
    python runlog.py --quiet python train_inline.py ... # only cmd, no output
                                                         # (stays terminal-only)
    python runlog.py --log my.log python train.py ...   # custom log file

Defaults:
    log file  : ./run.log  (current directory)
    output    : printed to terminal as normal AND appended to log (--tee
                behavior is now default)

The script preserves the wrapped process's exit code, so you can chain it.
"""

import argparse
import datetime
import os
import shlex
import subprocess
import sys


def parse_self_args(argv):
    """Parse runlog's own flags (--log, --tee, --quiet) and return the
    leftover command words. Stops at the first token that doesn't start
    with '--' so flags after the command (e.g. --shape Sshape) belong to
    the wrapped program, not us."""
    log_path = './run.log'
    quiet = False
    tee = True   # default: also log output
    i = 0
    while i < len(argv):
        a = argv[i]
        if a == '--log' and i + 1 < len(argv):
            log_path = argv[i + 1]; i += 2
        elif a == '--tee':
            tee = True; i += 1
        elif a == '--no-tee':
            tee = False; i += 1
        elif a == '--quiet':
            quiet = True; tee = False; i += 1
        elif a == '-h' or a == '--help':
            print(__doc__); sys.exit(0)
        else:
            break
    return log_path, tee, quiet, argv[i:]


def main():
    log_path, tee, quiet, cmd = parse_self_args(sys.argv[1:])
    if not cmd:
        print("runlog.py: no command supplied. See --help.")
        sys.exit(2)

    ts_start = datetime.datetime.now().strftime('%Y-%m-%d %H:%M:%S')
    cwd = os.getcwd()
    cmd_str = ' '.join(shlex.quote(c) for c in cmd)
    header = (f"\n{'=' * 70}\n"
              f"[{ts_start}]  cwd: {cwd}\n"
              f"$ {cmd_str}\n"
              f"{'-' * 70}\n")

    # Always append the header — even in --quiet mode the command itself
    # is recorded.
    with open(log_path, 'a', encoding='utf-8') as f:
        f.write(header)
        f.flush()

    if quiet:
        # Don't capture output; just spawn and wait.
        ret = subprocess.run(cmd).returncode
    elif tee:
        # Capture line by line, write to terminal AND log.
        proc = subprocess.Popen(
            cmd, stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
            bufsize=1, text=True, encoding='utf-8', errors='replace')
        with open(log_path, 'a', encoding='utf-8') as f:
            for line in proc.stdout:
                sys.stdout.write(line)
                sys.stdout.flush()
                f.write(line)
        proc.wait()
        ret = proc.returncode
    else:
        # No tee: print to terminal, don't capture.
        ret = subprocess.run(cmd).returncode

    ts_end = datetime.datetime.now().strftime('%Y-%m-%d %H:%M:%S')
    footer = (f"{'-' * 70}\n"
              f"[{ts_end}]  exit={ret}\n"
              f"{'=' * 70}\n")
    with open(log_path, 'a', encoding='utf-8') as f:
        f.write(footer)

    sys.exit(ret)


if __name__ == '__main__':
    main()
