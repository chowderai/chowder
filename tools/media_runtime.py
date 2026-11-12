"""Build, verify, or launch the pinned streaming runtime without Chowder Cloud.

Run with the Chowder package installed, or PYTHONPATH=python from its source checkout.
Build requires the checkout's reviewed patch/catalog, Git, and a C++17 compiler.
There is no upload or managed-cache mutation.
"""

import argparse
import json
import subprocess
import sys
from pathlib import Path

from chowder.whisper.media_runtime import build, environment, probe, verify

ROOT = Path(__file__).resolve().parents[1]


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    create = commands.add_parser("build")
    create.add_argument("--output", type=Path, required=True)
    create.add_argument("--runtime", type=Path, help="existing pinned managed GGML bundle")
    create.add_argument("--source", type=Path, help="optional existing upstream Git object store")
    for name in ("verify", "probe", "run"):
        child = commands.add_parser(name)
        child.add_argument("--bundle", type=Path, required=True)
        if name == "run":
            child.add_argument("argv", nargs=argparse.REMAINDER)
    args = parser.parse_args()
    if args.command == "build":
        runtime = args.runtime
        if runtime is None:
            from chowder.whisper.managed_runtime import prefetch_whisper_runtime

            runtime = prefetch_whisper_runtime()
        receipt = build(ROOT, args.output, runtime, args.source)
        subprocess.run(
            [sys.executable, __file__, "probe", "--bundle", str(args.output)], check=True
        )
        print(json.dumps(dict(bundle=str(args.output.resolve()), manifest=receipt)))
    elif args.command == "verify":
        print(json.dumps(verify(args.bundle)))
    elif args.command == "probe":
        print(json.dumps(dict(abi=probe(args.bundle))))
    else:
        argv = args.argv[1:] if args.argv[:1] == ["--"] else args.argv
        if not argv:
            parser.error("run requires a command after --")
        subprocess.run(
            [sys.executable, __file__, "probe", "--bundle", str(args.bundle)], check=True
        )
        raise SystemExit(subprocess.run(argv, env=environment(args.bundle)).returncode)


if __name__ == "__main__":
    main()
