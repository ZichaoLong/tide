#!/usr/bin/env python3
"""Select one immutable release before loading the project's modules."""

import os
import sys


def main():
    args = sys.argv[1:]
    root = os.path.dirname(os.path.realpath(__file__))
    if "--root" in args or any(a.startswith("--root=") for a in args):
        import argparse

        p = argparse.ArgumentParser(add_help=False, allow_abbrev=False)
        p.add_argument("--root", required=True)
        a, args = p.parse_known_args()
        root = os.path.realpath(a.root)
    try:
        version = os.path.realpath(os.path.join(root, "current"))
        if os.path.dirname(version) != os.path.join(root, "programs"):
            raise ValueError("invalid active program")
        # Standard-library lookups stay on the local image. Only the project's own
        # imports traverse the shared mount. The selected path is pinned across exec.
        loader = (
            "import sys,runpy; program=sys.argv.pop(1); sys.path.append(program); "
            "runpy.run_path(program+'/entry.py',run_name='__main__')"
        )
        os.execv(
            sys.executable,
            [
                sys.executable,
                "-I",
                "-B",
                "-u",
                "-c",
                loader,
                version,
                "--root",
                root,
                *args,
            ],
        )
    except (OSError, ValueError) as error:
        sys.exit(
            f"START entry root={root} reason={error}; install the cumulative program"
        )


if __name__ == "__main__":
    main()
