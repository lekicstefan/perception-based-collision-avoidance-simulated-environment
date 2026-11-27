from __future__ import annotations

import argparse
import time

from server.pipeline.config import ProcessorConfig
from server.pipeline.config_loader import load_config
from server.runtime.cli import parse_args
from server.runtime.pinning import parse_cpu_list, pin_process
from server.runtime.session import Session

LOOP_PAUSE_S = 1.5      # Unity sends END_OF_RUN five times over 0.4 s and then closes its sockets


def main() -> None:
    args = parse_args()
    config = load_config(args.config)
    pin_cpus(args.pin)
    try:
        run_sessions(args, config)
    except KeyboardInterrupt:
        print("\ninterrupted")


def pin_cpus(cpus: str | None) -> None:
    if cpus is None:
        return
    info = pin_process(parse_cpu_list(cpus))
    print(f"pinned to logical CPUs {info['cpus']}, priority {info['priority']}")


def run_sessions(args: argparse.Namespace, config: ProcessorConfig) -> None:
    """One session per run of the simulation; with --loop wait for the next one."""
    while True:
        status = Session(args, config).run()
        if not args.loop or status == "interrupted":
            break
        time.sleep(LOOP_PAUSE_S)


if __name__ == "__main__":
    main()