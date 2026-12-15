"""Run isolation and crash-safe checkpoint discovery."""

from contextlib import contextmanager
import json
import os
from pathlib import Path
import re
import tempfile
from uuid import uuid4

from medagent.training.config import EXPERIMENTS


CHECKPOINT_FILES = ("adapter_model.safetensors", "adapter_config.json", "tokenizer_config.json", "optimizer.pt",
                    "scheduler.pt", "rng_state.pth", "trainer_state.json", "training_args.bin")


def atomic_json(path, value):
    path = Path(path)
    with tempfile.NamedTemporaryFile(mode="w", encoding="utf-8", dir=path.parent, delete=False) as stream:
        name = stream.name
        try:
            json.dump(value, stream, ensure_ascii=True, indent=2, sort_keys=True, allow_nan=False)
            stream.write("\n")
            stream.flush()
            os.fsync(stream.fileno())
        except BaseException:
            stream.close()
            Path(name).unlink(missing_ok=True)
            raise
    try:
        os.replace(name, path)
    finally:
        Path(name).unlink(missing_ok=True)


def read_json(path):
    return json.loads(Path(path).read_text(encoding="utf-8"))


def run_path(root, experiment, run_id, *, smoke):
    if experiment not in EXPERIMENTS or not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_.-]{0,79}", run_id):
        raise ValueError("invalid experiment or run ID")
    root = Path(root).resolve()
    parent = root / "smoke_test" / EXPERIMENTS[experiment] if smoke else root / EXPERIMENTS[experiment]
    path = parent / run_id
    if path.resolve() != path:
        raise ValueError("run directories must not resolve through symlinks")
    return path


@contextmanager
def lock_run(path):
    """Hold an exclusive run lock until its file descriptor is closed."""
    with (path / ".run.lock").open("a+b") as stream:
        try:
            if os.name == "nt":
                import msvcrt

                stream.seek(0)
                msvcrt.locking(stream.fileno(), msvcrt.LK_NBLCK, 1)
            else:
                import fcntl

                fcntl.flock(stream, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except OSError as error:
            raise ValueError("another job is using this run directory") from error
        yield


def _checkpoint_files(path):
    return all((path / name).is_file() and (path / name).stat().st_size > 0 for name in CHECKPOINT_FILES)


def mark_checkpoint(path, identity, progress):
    required = CHECKPOINT_FILES + (("scaler.pt",) if progress.get("precision") == "fp16" else ())
    if not all((path / name).is_file() and (path / name).stat().st_size for name in required) or read_json(path / "trainer_state.json")["global_step"] != progress["optimizer_steps"]:
        raise ValueError("trainer did not produce a complete checkpoint")
    atomic_json(path / "complete.json", {"identity": identity, "progress": progress,
                                         "file_sizes": {name: (path / name).stat().st_size for name in required}})


def checkpoint_status(path, identity):
    try:
        match = re.fullmatch(r"checkpoint-([1-9][0-9]*)", path.name)
        if not match or path.is_symlink() or not _checkpoint_files(path):
            return None
        saved = read_json(path / "complete.json")
        state = read_json(path / "trainer_state.json")
        progress = saved["progress"]
        required = CHECKPOINT_FILES + (("scaler.pt",) if progress.get("precision") == "fp16" else ())
        if (saved["identity"] == identity and int(match[1]) == progress["optimizer_steps"] == state["global_step"]
                and all((path / name).stat().st_size == saved["file_sizes"][name] for name in required)):
            return progress
    except (OSError, ValueError, KeyError, TypeError):
        return None
    return None


def find_checkpoint(run, resume, identity):
    root = run / "checkpoints"
    if resume == "auto":
        candidates = [item for item in root.glob("checkpoint-*") if re.fullmatch(r"checkpoint-[1-9][0-9]*", item.name)]
        for path in sorted(candidates, key=lambda item: int(item.name.split("-")[-1]), reverse=True):
            progress = checkpoint_status(path, identity)
            if progress is not None:
                return path, progress
        raise ValueError("no complete compatible checkpoint in this run")
    path = Path(resume).absolute()
    if path.resolve().parent != root.resolve() or path.is_symlink():
        raise ValueError("resume checkpoint must belong to this experiment and run")
    progress = checkpoint_status(path, identity)
    if progress is None:
        raise ValueError("requested checkpoint is incomplete or incompatible")
    return path, progress


def preserve_newer_checkpoints(run, step):
    """Keep later or partial checkpoints out of Trainer's save/rotation namespace."""
    for path in (run / "checkpoints").glob("checkpoint-*"):
        match = re.fullmatch(r"checkpoint-([1-9][0-9]*)", path.name)
        if match and int(match[1]) > step:
            path.rename(path.with_name(f"archived-{path.name}-{uuid4().hex[:8]}"))
