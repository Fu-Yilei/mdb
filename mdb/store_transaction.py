"""Publish a complete store after all call and count writes succeed."""

from contextlib import contextmanager
from functools import partial
import json
import os
from pathlib import Path
import shutil
from tempfile import TemporaryDirectory


@contextmanager
def _publication_lock(dest):
    if os.name == "posix":
        import fcntl

        fd = os.open(dest.parent, os.O_RDONLY)
        try:
            fcntl.flock(fd, fcntl.LOCK_EX)
            yield
        finally:
            os.close(fd)
    else:
        # mkdir is exclusive across processes on platforms without POSIX directory locks.
        lock = dest.with_name(f".{dest.name}.publish-lock")
        lock.mkdir()
        try:
            yield
        finally:
            lock.rmdir()


def _copy_for_append(source, target, *, cohort, sealed_blocks):
    """Share sealed column blocks. Only a partially filled tail block may be edited."""
    source = Path(source)
    if source.name.startswith("block_") and source.suffix == ".npy":
        block = int(source.stem.split("_")[-1])
        view = source.parents[2]
    elif (
        source.parent.name == "matrix.zarr"
        and len(source.name.split(".")) == 2
        and all(part.isdigit() for part in source.name.split("."))
    ):
        block = int(source.name.split(".")[1])
        view = source.parents[3]
    else:
        return shutil.copy2(source, target)
    view = cohort / "views" / view.name
    if view not in sealed_blocks:
        with (view / "view_manifest.json").open() as handle:
            meta = json.load(handle)
        sealed_blocks[view] = meta["n_samples"] // meta["block_size"]
    if block < sealed_blocks[view]:
        try:
            return os.link(source, target)
        except OSError:
            pass
    return shutil.copy2(source, target)


@contextmanager
def staged_store(destination, *, append=False):
    dest = Path(destination).absolute()
    if dest.is_symlink() or (dest.exists() and not dest.is_dir()):
        raise ValueError(f"Output must be a store directory: {dest}")
    dest.parent.mkdir(parents=True, exist_ok=True)
    initial = dest.stat() if dest.exists() else None
    with TemporaryDirectory(dir=dest.parent, prefix=f".{dest.name}.") as workspace:
        temporary = Path(workspace) / "store"
        if append:
            shutil.copytree(
                dest, temporary, copy_function=partial(_copy_for_append, cohort=dest, sealed_blocks={})
            )
        yield str(temporary)
        with _publication_lock(dest):
            current = dest.stat() if dest.exists() else None
            if (initial is None) != (current is None) or (initial and not os.path.samestat(initial, current)):
                raise RuntimeError(f"Another writer updated {dest}. Retry using the current store.")
            backup = Path(workspace) / "previous"
            if current:
                dest.rename(backup)
            try:
                temporary.rename(dest)
            except BaseException:
                if current:
                    backup.rename(dest)
                raise
