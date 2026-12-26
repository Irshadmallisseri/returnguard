"""Short-lived real loopback processes for the integration tests and gate."""

import socket
import subprocess
from contextlib import contextmanager
from time import monotonic, sleep

import httpx

from .qdrant import environment, install


def free_port():
    # Qdrant also binds the following port for gRPC.
    with socket.socket() as sock, socket.socket() as adjacent:
        sock.bind(("127.0.0.1", 0))
        port = sock.getsockname()[1]
        adjacent.bind(("127.0.0.1", port + 1))
        return port


@contextmanager
def running(command, work, env, ready):
    log = work / "service.log"
    with log.open("a") as stream, httpx.Client(trust_env=False, timeout=2) as client:
        process = subprocess.Popen(
            command, cwd=work, env=env, stdout=stream, stderr=subprocess.STDOUT
        )
        try:
            deadline = monotonic() + 150
            while process.poll() is None and monotonic() < deadline:
                try:
                    if client.get(ready).is_success:
                        break
                except httpx.TransportError:
                    pass
                sleep(0.15)
            else:
                raise RuntimeError(
                    f"Startup failed for {command[0]}: {log.read_text()[-1500:]}"
                )
            yield
        finally:
            if process.poll() is None:
                process.terminate()
                try:
                    process.wait(timeout=15)
                except subprocess.TimeoutExpired:
                    process.kill()
                    process.wait()


def qdrant_service(directory, port):
    return running(
        [install()], directory, environment(port), f"http://127.0.0.1:{port}/readyz"
    )
