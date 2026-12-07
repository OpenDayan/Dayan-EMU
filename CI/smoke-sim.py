#!/usr/bin/env python3
"""Check an assembled simulator package on a Linux host."""

import argparse
import os
from pathlib import Path
import signal
import subprocess
import tempfile
import time


def wait_for(process, log, marker, start=0):
    deadline = time.monotonic() + 20
    while time.monotonic() < deadline:
        output = log.read_text(errors='replace')
        if marker in output[start:]:
            return len(output)
        if process.poll() is not None:
            break
        time.sleep(0.05)
    raise RuntimeError(f'Missing {marker!r} in {log}\n{output}')


def send(process, command):
    process.stdin.write(command + '\n')
    process.stdin.flush()


def check_kernel_breakpoints(cli, endpoint, log, client, kernels):
    for index, kernel in enumerate(kernels):
        symbol = f'k{index}_sequence_kernel'
        send(cli, f'break {symbol}')
        offset = wait_for(cli, log, f'({symbol}) pending.')
        send(cli, 'c')
        offset = wait_for(cli, log, '*running', offset)
        with subprocess.Popen([client, kernel, '1'], stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                              env=dict(os.environ, DAYAN_SERVER_SOCKET=str(endpoint)), text=True) as launcher:
            try:
                offset = wait_for(cli, log, f'func="{symbol}"', offset)
                send(cli, f'info address {symbol}')
                offset = wait_for(cli, log, f'Symbol "{symbol}" is a function', offset)
                send(cli, 'info args')
                offset = wait_for(cli, log, f'debug_value_{index} = ', offset)
                send(cli, f'disable {index + 1}')
                send(cli, 'c')
                output = launcher.communicate(timeout=12)[0]
                assert launcher.returncode == 0 and 'consecutive launches passed: 1' in output, output
            finally:
                if launcher.poll() is None:
                    launcher.kill()
        cli.send_signal(signal.SIGINT)
        wait_for(cli, log, 'signal-name="SIGINT"', offset)


def check_baremetal(program, directory, elf, endpoint, environment):
    image = directory / 'device, smoke test.elf'
    image.write_bytes(elf.read_bytes())
    missing = directory / 'missing.elf'
    environment = dict(environment, DAYAN_BOOTROM=str(missing), DAYAN_FIRMWARE=str(missing),
                       DAYAN_API_ELF=str(missing))
    run = subprocess.run([program, '--run', '--elf', image, '--socket', endpoint],
                         cwd=directory, env=environment, capture_output=True, text=True, timeout=20)
    assert run.returncode == 0, run.stdout + run.stderr
    assert 'bare-metal backend, 1 cores' in run.stdout, run.stdout
    assert '[test] suite: PASS (0)' in run.stdout and 'Test passed (result 0).' in run.stdout, run.stdout
    assert 'dayan_server:' not in run.stdout and 'XDMA' not in run.stdout, run.stdout
    assert endpoint.is_socket()


def smoke(program, directory, client, kernels, baremetal, host_tests):
    for flag in ('--embedded', '--legacy'):
        removed = subprocess.run([program, flag], cwd=directory,
                                 capture_output=True, text=True, timeout=5)
        assert removed.returncode == 2 and f'unrecognized arguments: {flag}' in removed.stderr
    unsupported = subprocess.run([program, '--run', '--cores', '8'], cwd=directory,
                                 capture_output=True, text=True, timeout=5)
    assert unsupported.returncode == 2 and 'supports 1-4 cores' in unsupported.stderr
    processes = []
    private_dirs = []
    try:
        for name, interface, cores in (('cli', '--cli', '1'), ('run', '--run', '4')):
            endpoint = directory / (name + '.sock')
            log = directory / (name + '.log')
            environment = dict(os.environ, LC_ALL='C')
            environment.pop('NPU_CMODEL_HARTS', None)
            environment.pop('SIM_DAYAN_CORE_MASK', None)
            topology = ['--cores', cores] if name == 'run' else []
            with log.open('w') as output:
                process = subprocess.Popen(
                    [program, interface, '--socket', endpoint, *topology,
                     '--memory-mib', '256', '--timeout-ms', '15000'],
                    cwd=directory, env=environment, stdin=subprocess.PIPE, stdout=output,
                    stderr=subprocess.STDOUT, text=True)
            processes.append((process, endpoint, log))
        for process, endpoint, log in processes:
            wait_for(process, log, 'Dayan ready.')
            private_dirs.append(endpoint.readlink().parent)
        if host_tests:
            _, endpoint, _ = processes[1]
            subprocess.run([host_tests], cwd=directory, check=True, timeout=120,
                           env=dict(environment, DAYAN_SERVER_SOCKET=str(endpoint),
                                    SIM_DAYAN_TESTS='*'))

        assert 'embedded backend, 1 cores' in processes[0][2].read_text()
        assert all(not (path / 'xdma').exists() and not list(path.glob('card0_dayan_*'))
                   for path in private_dirs)
        assert len(set(private_dirs)) == 2

        cli, endpoint, log = processes[0]
        conflict = subprocess.run([program, '--run', '--socket', endpoint], cwd=directory,
                                  capture_output=True, text=True, timeout=5)
        assert conflict.returncode == 1 and 'owned by another launcher' in conflict.stderr
        for process, active_endpoint, _ in processes:
            assert process.poll() is None and active_endpoint.is_socket()
        if baremetal:
            check_baremetal(program, directory, baremetal, endpoint, environment)

        send(cli, 'gdb')
        wait_for(cli, log, 'Connected to QEMU.')
        send(cli, 'info threads')
        wait_for(cli, log, 'Target Id')
        send(cli, 'n')
        wait_for(cli, log, 'end-stepping-range')
        send(cli, 'help n')
        offset = wait_for(cli, log, 'Step program, proceeding through subroutine calls.')
        if kernels:
            check_kernel_breakpoints(cli, endpoint, log, client, kernels)
            offset = len(log.read_text())
        send(cli, 'c')
        offset = wait_for(cli, log, '*running', offset)
        cli.send_signal(signal.SIGINT)
        wait_for(cli, log, 'signal-name="SIGINT"', offset)
        send(cli, ':detach')
        wait_for(cli, log, 'GDB exited (0)')
        send(cli, 'q')
        assert cli.wait(timeout=10) == 0
        driver = processes[1][0]
        driver.terminate()
        assert driver.wait(timeout=10) == 0
        assert all(not os.path.lexists(endpoint) for _, endpoint, _ in processes)
        assert all(not path.exists() for path in private_dirs)
    finally:
        for process, _, _ in processes:
            if process.poll() is None:
                process.terminate()
                try:
                    process.wait(timeout=10)
                except subprocess.TimeoutExpired:
                    process.kill()
                    process.wait()
            process.stdin.close()


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('program', type=Path)
    parser.add_argument('--client', type=Path)
    parser.add_argument('--kernel', action='append', type=Path, default=[])
    parser.add_argument('--baremetal', type=Path)
    parser.add_argument('--host-tests', type=lambda value: Path(value).resolve())
    args = parser.parse_args()
    if args.kernel and not args.client:
        parser.error('--kernel requires --client')
    with tempfile.TemporaryDirectory(prefix='dy-smoke-', dir='/tmp') as directory:
        smoke(args.program.resolve(), Path(directory), args.client, args.kernel, args.baremetal, args.host_tests)
    print('Simulator smoke passed')
