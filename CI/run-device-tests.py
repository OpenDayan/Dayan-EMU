#!/usr/bin/env python3
"""Build Dayan-base device tests and run their ELF images on Dayan-emu."""

import argparse
from concurrent.futures import ThreadPoolExecutor, as_completed
import json
import os
from pathlib import Path
import signal
import subprocess
import tempfile
from threading import Event
import time


MAILBOX = {
    'alive': (0x83ffffc0, 0xcafe0001),
    'result': (0x83ffffc8, 0),
    'done': (0x83ffffd0, 0xdead0001),
}


def number(value):
    return int(value, 0) if isinstance(value, str) else int(value)


def test_timeout(metadata, override):
    if 'mailbox' in metadata:
        for key, expected in MAILBOX.items():
            entry = metadata['mailbox'][key]
            if (number(entry['addr']), number(entry['value'])) != expected:
                raise ValueError(f'unsupported {key} mailbox')
    for region in metadata.get('memory_init', []):
        # Each simulator starts with zero-filled DRAM.
        if region.get('pattern') != 'constant' or number(region['value']) != 0:
            raise ValueError(f'unsupported initialization for {region["name"]}')
    timeout = override or number(metadata.get('timeout', {}).get('qemu_seconds', 120))
    if timeout <= 0:
        raise ValueError('timeout must be positive')
    return timeout


def run_test(args, name, metadata, elf, output, cancelled):
    directory = output / name
    directory.mkdir(parents=True)
    log = directory / 'sim.log'
    try:
        timeout = test_timeout(json.loads(metadata.read_text()), args.timeout)
        command = [args.sim, '--run', '--qemu', args.qemu, '--elf', elf, '-c', '1', '--memory-mib', '4096']
        with log.open('wb') as stream, subprocess.Popen(
                command, cwd=directory, stdout=stream, stderr=subprocess.STDOUT) as simulator:
            deadline = time.monotonic() + timeout
            while simulator.poll() is None and time.monotonic() < deadline and not cancelled.wait(0.05):
                pass
            if simulator.poll() is None:
                simulator.terminate()
                try:
                    simulator.wait(timeout=5)
                except subprocess.TimeoutExpired:
                    simulator.kill()
                return 'interrupted' if cancelled.is_set() else f'timed out after {timeout}s'
            if simulator.returncode:
                return f'simulator exited with {simulator.returncode}'
        with log.open(errors='replace') as stream:
            if not any(line.rstrip() == '[sim] Test passed (result 0).' for line in stream):
                return 'missing successful Device test result'
    except (KeyError, OSError, ValueError) as error:
        return str(error)
    return None


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--sim', type=Path, required=True)
    parser.add_argument('--qemu', type=Path, required=True)
    parser.add_argument('--dayan-base', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--build-jobs', type=int, required=True)
    parser.add_argument('--uram-size', required=True, help='per-core URAM bytes of the simulator')
    parser.add_argument('--jobs', type=int, default=os.getenv('DEVICE_TEST_JOBS', '8'))
    parser.add_argument('--timeout', type=int, default=os.getenv('DEVICE_TEST_TIMEOUT'))
    parser.add_argument('tests', nargs='*', help='paths relative to device_tests (default: all)')
    args = parser.parse_args()
    if args.jobs <= 0 or (args.timeout is not None and args.timeout <= 0):
        parser.error('jobs and timeout must be positive')

    source = args.dayan_base / 'device_tests'
    tests = {path.parent.relative_to(source).as_posix(): path for path in source.rglob('meta.json')}
    selected = list(dict.fromkeys(args.tests)) if args.tests else sorted(tests)
    if not selected:
        parser.error(f'no tests found in {source}')
    for name in selected:
        if name not in tests:
            parser.error(f'unknown Device test: {name}')
    build = args.dayan_base / 'build/device_tests'
    images = {name: build / name / (tests[name].parent.name + '.elf') for name in selected}
    subprocess.run(['make', '-C', args.dayan_base / 'device', '-j', str(args.build_jobs),
                    f'DEVICE_TEST_BUILD={build}', 'HARTS=8',
                    f'URAM_SIZE={args.uram_size}', *images.values()], check=True)

    args.output.mkdir(parents=True, exist_ok=True)
    output = Path(tempfile.mkdtemp(prefix='run-', dir=args.output))
    print(f'Running {len(selected)} Device tests, logs in {output}', flush=True)
    failures = 0
    cancelled = Event()

    def terminate(_signal, _frame):
        raise KeyboardInterrupt

    signal.signal(signal.SIGTERM, terminate)
    with ThreadPoolExecutor(max_workers=args.jobs) as workers:
        try:
            runs = {workers.submit(run_test, args, name, tests[name], images[name], output, cancelled): name
                    for name in selected}
            for run in as_completed(runs):
                name = runs[run]
                error = run.result()
                if error:
                    failures += 1
                    print(f'FAIL {name} ({error})', flush=True)
                else:
                    print(f'PASS {name}', flush=True)
        except KeyboardInterrupt:
            cancelled.set()
            workers.shutdown(wait=True, cancel_futures=True)
            return 130
    print(f'{len(selected) - failures} passed, {failures} failed. Logs in {output}')
    return int(failures != 0)


if __name__ == '__main__':
    raise SystemExit(main())
