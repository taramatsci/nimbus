"""Smoke-test a staged server bundle under the microscope PC's own Python.

Run with the interpreter, NumPy and pyzmq the microscope PC has, never with
nimbus installed. That is the whole point: the bundle is a copy that must work
on a machine where nothing can be installed (WinPython 3.8.9 with numpy 1.24.4
and pyzmq 22.0.3 on the Themis; Miniconda 3.12 on the F200).

    python bundle_smoke.py <bundle>/nimbus <vendor> <expected-revision>

Checks, in order:
1. every file in the bundle compiles under this Python;
2. the server module imports with the vendor library absent (PyJEM and
   comtypes are guarded, as on a development machine);
3. it reports a non-empty route table and the staged build stamp, so the
   stale-server check a client relies on works on this interpreter too.

Kept to the standard library and Python 3.8 syntax, because it runs there.
"""

import compileall
import importlib
import sys
from pathlib import Path

MODULES = {
    "jeol": "nimbus.servers.jeol.server",
    "tfs": "nimbus.servers.tfs.themis_server",
}


def main(argv):
    bundle, vendor, revision = Path(argv[1]), argv[2], argv[3]
    server_dir = bundle / "server"
    print(f"Python {sys.version.split()[0]} on {sys.platform}; bundle {bundle}")

    if not compileall.compile_dir(str(server_dir), quiet=1, force=True):
        print("FAIL: the bundle does not compile under this Python")
        return 1

    sys.path.insert(0, str(server_dir))
    module = importlib.import_module(MODULES[vendor])
    print(f"imported {module.__name__} from {module.__file__}")
    if not str(Path(module.__file__).resolve()).startswith(str(server_dir.resolve())):
        print("FAIL: imported from outside the bundle; nimbus must not be installed here")
        return 1

    from nimbus.servers.runlock import dispatch_routes, server_build

    routes = dispatch_routes(module._dispatch)
    if not routes:
        print("FAIL: no route table; a client could not detect a stale server")
        return 1
    print(f"{len(routes)} routes, including identify: {'identify' in routes}")
    if "identify" not in routes:
        print("FAIL: no identify route")
        return 1

    build = server_build()
    print(f"build: {build}")
    if build.get("revision") != revision:
        print(f"FAIL: build revision {build.get('revision')!r}, expected {revision!r}")
        return 1

    import numpy
    import zmq

    print(f"numpy {numpy.__version__}, pyzmq {zmq.__version__}: OK")
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv))
