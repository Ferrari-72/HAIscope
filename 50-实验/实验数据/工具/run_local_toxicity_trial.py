"""Run a separate development preset using the frozen local Qwen runner."""

import argparse
import importlib.util
from pathlib import Path
import sys


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("trial", type=Path)
    parser.add_argument("stage", choices=("old", "new"))
    parser.add_argument("weights", type=Path)
    parser.add_argument("server", type=Path)
    parser.add_argument("--record-requests", action="store_true")
    args = parser.parse_args()
    experiments = Path(__file__).resolve().parents[1]
    frozen_runner = experiments / "ToxiCN-本地千问归属小试-v1/run.py"
    spec = importlib.util.spec_from_file_location("local_toxicity", frozen_runner)
    runner = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(runner)
    runner.RUN = args.trial
    runner.PRESET = args.trial / "preset.json"
    sys.argv = [str(frozen_runner), args.stage, str(args.weights), str(args.server),
                str(args.trial / (args.stage + ".json"))]
    if args.record_requests:
        from local_trial_request_log import record_run
        record_run(runner, args.trial, args.stage)
    else:
        runner.main()


if __name__ == "__main__":
    main()
