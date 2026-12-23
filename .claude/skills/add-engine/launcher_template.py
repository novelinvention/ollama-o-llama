#!/usr/bin/env python3
"""Launcher: lets an engine with different options be used as a router engine. Copy, fill in the two marked parts,
make it executable (chmod +x), and name it as the engine's `bin` in router.yaml."""
import os
import sys

ENGINE = "/path/to/your-engine"          # 1. the engine's program

args = sys.argv[1:]
if args == ["--version"]:                # the config screen's "Test binary" button
    os.execv(ENGINE, [ENGINE, "--version"])


def opt(name, default=None):
    return args[args.index(name) + 1] if name in args else default


model, ctx, host, port = opt("-m"), opt("-c"), opt("--host", "127.0.0.1"), opt("--port")

# 2. the engine's own options; read its --help. Options the router sends that are not used here are dropped.
command = [ENGINE, "--model", model, "--context", ctx, "--host", host, "--port", port]

os.execv(ENGINE, command)                # exec, so the router's stop signal reaches the engine itself
