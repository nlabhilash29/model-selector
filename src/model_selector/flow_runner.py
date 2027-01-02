"""Run one function of the person's program on each input, and write down what came back.

This file is copied to a temporary folder and started by itself, with the Python that runs the
person's program, so it uses only the standard library.

    python flow_runner.py check ROOTS FILE FUNCTION
    python flow_runner.py run ROOTS FILE FUNCTION INPUTS.json OUTPUT.json RUNS

ROOTS are the repositories the program is made of, joined the way PATH is. FILE is a full path.
"""

import asyncio
import importlib.util
import inspect
import json
import os
import sys
import threading
import time
import traceback


# Waits before another try when a service is busy or briefly down. Limits are often per minute.
WAITS = [float(x) for x in os.environ.get("MODEL_SELECTOR_FLOW_WAITS", "10,30,60").split(",") if x]
_BUSY = ("RateLimitError", "APIConnectionError", "APITimeoutError", "InternalServerError", "OverloadedError", "ServiceUnavailableError")


def _busy(exc):
    """True when the service, not the program or the model, is the likely reason."""
    status = getattr(exc, "status_code", None) or getattr(exc, "code", None)
    text = str(exc).lower()
    return (
        type(exc).__name__ in _BUSY
        or status in (408, 429, 500, 502, 503, 504, 529)
        or "rate limit" in text
        or "error code: 429" in text
        or "timed out" in text
    )


_LOOP = None


def _wait_for(value):
    # One loop for the whole run: async clients made once by the program stay usable.
    global _LOOP
    if _LOOP is None:
        _LOOP = asyncio.new_event_loop()
        asyncio.set_event_loop(_LOOP)
    return _LOOP.run_until_complete(value)


def _refused(exc):
    """True when a key was missing or turned down."""
    status = getattr(exc, "status_code", None) or getattr(exc, "code", None)
    return type(exc).__name__ in ("AuthenticationError", "PermissionDeniedError") or status in (401, 403)


def _one(target, text):
    for tries, wait in enumerate([*WAITS, None], start=1):
        started = time.monotonic()
        try:
            value = target(text)
            if inspect.isawaitable(value):
                value = _wait_for(value)
            row = {"output": value if isinstance(value, str) else json.dumps(value, default=str)}
        except Exception as exc:  # noqa: BLE001 - a failing flow is a result to report
            if _busy(exc) and wait is not None:
                time.sleep(wait)
                continue
            row = {"error": f"{type(exc).__name__}: {exc}"[:300], "trace": traceback.format_exc()[-1500:]}
            if _busy(exc):
                row["busy"] = True
            if _refused(exc):
                row["refused"] = True
        row["tries"] = tries
        row["seconds"] = time.monotonic() - started
        return row


def _import(roots, path):
    # The file's own folder, each repository and its src folder, then the folder that holds them.
    here = os.path.dirname(path)
    first = [here, *roots, *[os.path.join(root, "src") for root in roots], *[os.path.dirname(root) for root in roots]]
    sys.path[:1] = [folder for folder in dict.fromkeys(first) if os.path.isdir(folder)]
    name, top = os.path.splitext(os.path.basename(path))[0], here
    while os.path.isfile(os.path.join(top, "__init__.py")) and top not in roots:
        name, top = os.path.basename(top) + "." + name, os.path.dirname(top)
    if top != here:  # A file inside a package, which may use relative imports.
        sys.path = [top, *[folder for folder in sys.path if folder != here]]
        return importlib.import_module(name)
    spec = importlib.util.spec_from_file_location("flow_entry", path)
    module = importlib.util.module_from_spec(spec)
    sys.modules["flow_entry"] = module  # Dataclasses look their module up here.
    spec.loader.exec_module(module)
    return module


def _load(roots, path, function):
    module = _import(roots, path)
    file = os.path.basename(path)
    target = getattr(module, function, None)
    if not callable(target):
        raise SystemExit(f"FLOW: there is no function '{function}' in {file}.")
    try:
        inspect.signature(target).bind("text")
    except (TypeError, ValueError):
        raise SystemExit(f"FLOW: '{function}' must take one piece of text.")
    return target


def main(argv):
    mode, roots, file, function = argv[:4]
    roots = [os.path.realpath(root) for root in roots.split(os.pathsep)]
    file = os.path.realpath(file)
    called = set()

    def watch(frame, event, _arg):
        if event == "call":
            name = os.path.realpath(frame.f_code.co_filename)
            for number, root in enumerate(roots):
                if name.startswith(root + os.sep):
                    called.add((number, os.path.relpath(name, root).replace(os.sep, "/"), frame.f_code.co_name))

    try:
        target = _load(roots, file, function)
    except ModuleNotFoundError as exc:
        raise SystemExit(f"FLOW: a package your program needs is missing: {exc}")
    except Exception as exc:  # noqa: BLE001
        raise SystemExit(f"FLOW: your program could not be loaded: {type(exc).__name__}: {exc}")
    if mode == "check":
        return
    inputs_path, output_path, runs = argv[4], argv[5], int(argv[6])
    with open(inputs_path, encoding="utf-8") as handle:
        inputs = json.load(handle)
    results = []
    threading.setprofile(watch)
    sys.setprofile(watch)
    for index, text in enumerate(inputs):
        for _ in range(runs):
            row = _one(target, text)
            row["input"] = index
            results.append(row)
    sys.setprofile(None)
    with open(output_path, "w", encoding="utf-8") as handle:
        json.dump({"results": results, "called": sorted(called), "leaked": _from_originals()}, handle)


def _from_originals():
    """Files loaded from the person's own folders, not from the copy. An installed package can do that."""
    originals = [os.path.realpath(p) + os.sep for p in os.environ.get("MODEL_SELECTOR_FLOW_ORIGINALS", "").split(os.pathsep) if p]
    found = []
    for module in list(sys.modules.values()):
        name = getattr(module, "__file__", None)
        installed = name and ("site-packages" in name or os.sep + "lib" + os.sep + "python" in name.lower())
        if name and not installed and any(os.path.realpath(name).startswith(root) for root in originals):
            found.append(name)
    return sorted(found)[:3]


if __name__ == "__main__":
    main(sys.argv[1:])
