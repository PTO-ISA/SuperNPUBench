#!/usr/bin/env python3
"""Preserve C++ main semantics while exposing its symbol to the PE launcher."""

import os
import subprocess
import sys

args = sys.argv[1:]
code = subprocess.call([os.environ["LINX_HOST_CXX"], *args])
if code == 0 and "-c" in args and "-o" in args:
    code = subprocess.call(
        [
            os.environ.get("LINX_HOST_OBJCOPY", "objcopy"),
            "--redefine-sym",
            "main=supernpubench_main",
            args[args.index("-o") + 1],
        ]
    )
raise SystemExit(code)
