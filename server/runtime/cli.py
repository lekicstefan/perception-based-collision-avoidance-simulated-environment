import argparse


def parse_args() -> argparse.Namespace:
    ap = argparse.ArgumentParser()
    ap.add_argument("--name", default="", help="run folder runs/<name>, default runs/<date_time>")
    ap.add_argument("--config", default="default", help="processor settings: configs/processor/<config>.json")
    ap.add_argument("--load-ms", type=float, default=0.0, help="extra busy work per bundle, to test the timing")
    ap.add_argument("--script", choices=["none", "drive"], default="none", help="drive: scripted objects for the drive_test scenario")
    ap.add_argument("--seconds", type=float, default=None, help="stop after this many seconds")
    ap.add_argument("--pin", default=None, metavar="CPUS", help="logical CPUs to pin this process to, for example 2,4 or 2-5")
    ap.add_argument("--loop", action="store_true", help="after a run wait for the next one (the name gets _2, _3 ... when it exists)")
    return ap.parse_args()