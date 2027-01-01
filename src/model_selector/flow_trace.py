"""Put on PYTHONPATH inside each container, to note which code of the program ran.

Python loads a module called sitecustomize as it starts; this file is copied in under that name.
For each function it notes a fingerprint of the file's contents, so the tool can tell its changed
copy from any other version. It uses only the standard library, and never stops the program.
"""

import hashlib
import os
import sys
import sysconfig
import threading


def _start():
    folder = os.environ.get("MODEL_SELECTOR_TRACE_OUT")
    if not folder:
        return
    service = os.environ.get("MODEL_SELECTOR_SERVICE", "")
    seen, prints = set(), {}
    try:
        handle = open(os.path.join(folder, f"{service}-{os.getpid()}.txt"), "a", encoding="utf-8")
    except OSError:
        return
    library = os.path.realpath(sysconfig.get_paths()["stdlib"]) + os.sep
    mine = os.path.dirname(os.path.abspath(__file__)) + os.sep

    def fingerprint(name):
        if name not in prints:
            try:
                with open(name, "rb") as source:
                    prints[name] = hashlib.sha256(source.read().replace(b"\r\n", b"\n")).hexdigest()
            except OSError:
                prints[name] = ""
        return prints[name]

    def watch(frame, event, _arg):
        if event != "call":
            return
        name = frame.f_code.co_filename
        key = (name, frame.f_code.co_name)
        if key in seen:
            return
        seen.add(key)
        if name.startswith("<") or not name.endswith(".py"):
            return
        full = os.path.abspath(name)
        if full.startswith(mine) or (full.startswith(library) and "-packages" not in full):
            return
        try:
            mark = fingerprint(full)
            if mark:
                handle.write(f"{mark}\t{frame.f_code.co_name}\n")
                handle.flush()
        except (OSError, ValueError):
            pass

    threading.setprofile(watch)
    sys.setprofile(watch)


try:
    _start()
except Exception:  # noqa: BLE001  # nosec B110 - watching must never break the program
    pass
