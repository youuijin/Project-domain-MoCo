"""Load common simulation configurations and dispatch grouped project commands."""

import argparse
import json
from pathlib import Path
import sys

PROJECT = Path(__file__).resolve().parent
CONFIGS = PROJECT / "configs"


def config(name, *, overrides=None, directory=CONFIGS):
    """Load an independent JSON config, optionally overriding top-level fields."""
    values = json.loads((Path(directory) / f"{name}.json").read_text())
    if overrides:
        values.update(overrides)
    return values


def snapshot():
    """Return the full common configuration for persisted run provenance."""
    return {name: config(name) for name in ("phantom", "scanner", "simulation")}


def run_command(description, handlers, argv=None):
    """Dispatch a command while keeping each existing argument parser intact."""
    argv = sys.argv[1:] if argv is None else argv
    parser = argparse.ArgumentParser(description=description)
    parser.add_argument("command", choices=tuple(handlers))
    command = parser.parse_args(argv[:1]).command
    handlers[command](argv[1:])
