"""Host-local process locks shared by controlled inference experiments."""

from contextlib import contextmanager
import fcntl
import os
from pathlib import Path
import socket


@contextmanager
def lock(path, exclusive=True):
    path = Path(path); path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a+") as stream:
        try:
            fcntl.flock(stream, (fcntl.LOCK_EX if exclusive else fcntl.LOCK_SH) | fcntl.LOCK_NB)
        except BlockingIOError:
            raise RuntimeError(f"Runner activity is locked: {path}") from None
        if exclusive:
            stream.seek(0); stream.truncate()
            stream.write(f"{socket.gethostname()} pid={os.getpid()}\n"); stream.flush()
        # The open file description keeps the lock while an explicitly passed
        # descriptor is still alive in a worker process.
        yield stream.fileno()


def activity(measurement=False):
    # Host-local namespace is common even when campaigns use different stores.
    return lock(Path("/tmp")/f"inference-study-{os.getuid()}"/"activity.lock", measurement)
