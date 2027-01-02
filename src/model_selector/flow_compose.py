"""Run a flow made of services with the person's own Docker Compose file, on copies of their code.

The person's file is read, then rewritten into a file used only for this check:

- every volume and network gets a new name that belongs to the check, and starts empty;
- images are built under the check's own name, and no tag of the person's is written;
- anything that reaches outside the copies (external volumes or networks, folders elsewhere on
  the computer, the Docker socket, another container) stops the check before anything starts.

It is started as its own Compose project, sent each input on this computer only, and removed.
A change counts as checked only when the changed file itself is seen to run, matched by content.
"""

from __future__ import annotations

import hashlib
import base64
import json
import os
import re
import shutil
import socket
import subprocess  # nosec B404 - runs the person's Compose file, after they agree
import tempfile
import time
import urllib.error
import urllib.request
from collections import Counter
from pathlib import Path
from typing import Any, Callable
from urllib.parse import urlparse, urlunparse

from model_selector import flow_check as flows

READY_S = 900  # Building, and then starting.
REPLY_S = 180
_PROJECT = "model-selector-check"
_TRACE_DIR = "/model_selector_trace"
_KEYS = ("OPENROUTER_API_KEY", "OPENAI_API_KEY", "ANTHROPIC_API_KEY")
_PROVIDER = r"(?:openrouter\.ai|api\.openai\.com|api\.anthropic\.com)"
_BUSY_LOG = re.compile(
    r"\bRateLimitError\b|\berror code: (?:429|5\d\d)\b|\b429 Too Many|\brate limit (?:exceeded|reached)|\bOverloadedError\b|\boverloaded_error\b"
    r"|\b(?:APITimeoutError|APIConnectionError|InternalServerError|ServiceUnavailableError)\b"
    rf"|{_PROVIDER}\S* \"?HTTP/[\d.]+ (?:429|5\d\d)",
    re.IGNORECASE,
)
_REFUSED_LOG = re.compile(
    rf"\b(?:AuthenticationError|PermissionDeniedError)\b|\berror code: 40[13]\b|\b401 Unauthorized|{_PROVIDER}\S* \"?HTTP/[\d.]+ 40[13]", re.IGNORECASE
)
_MODEL_LOG = re.compile(
    rf"\b(?:NotFoundError|BadRequestError|APIStatusError|UnprocessableEntityError)\b|\berror code: 4(?!0[13]\b|29\b)\d\d\b|{_PROVIDER}\S* \"?HTTP/[\d.]+ 4(?!0[13]\b|29\b)\d\d",
    re.IGNORECASE,
)
# Service settings that hand a container part of the computer.
_NOT_ALLOWED = ("volumes_from", "devices", "privileged", "cap_add", "pid", "ipc", "cgroup", "cgroup_parent", "userns_mode", "device_cgroup_rules", "extends", "external_links", "credential_spec", "use_api_socket", "provider")


def local_address(text: str) -> str:
    """Only this computer. Inputs are never sent to a shared or live system."""
    url = text.strip()
    if "://" not in url:
        url = "http://" + url
    parsed = urlparse(url)
    try:
        port = parsed.port
    except ValueError:
        port = 0
    if parsed.scheme != "http" or parsed.hostname not in {"localhost", "127.0.0.1"} or port == 0 or parsed.username or parsed.password:
        raise flows.FlowStopped("The address has to be on this computer, like http://localhost:8000/handle.")
    return url


def shown_address(url: str) -> str:
    """For the report and pull request: no query, which could hold a token."""
    return urlunparse(urlparse(url)._replace(query="", fragment=""))


def port_of(url: str) -> int:
    return urlparse(url).port or 80


def find_compose(text: str, repos: list[Path]) -> Path:
    name = text.strip().strip("\"'")
    if not name:
        raise flows.FlowStopped("Type the path of your Compose file.")
    for base in [None, *repos]:
        path = (Path(name).expanduser() if base is None else base / name).resolve()
        if path.is_file() and path.suffix in {".yml", ".yaml"}:
            return path
    raise flows.FlowStopped(f"There is no Compose file called {name} here or in your repositories.")


def _run(command: list[str], *, cwd: Path | None = None, env: dict[str, str] | None = None, timeout: int = 120) -> subprocess.CompletedProcess[str]:
    try:
        return subprocess.run(command, cwd=cwd, env=env, capture_output=True, text=True, timeout=timeout, check=False)  # nosec B603
    except subprocess.TimeoutExpired:
        raise flows.FlowStopped(f"Docker took more than {max(1, timeout // 60)} minutes, so the check stopped.") from None


def _usual_folders() -> list[Path]:
    """Where Docker Desktop and the common installers put the command."""
    home = Path.home() / ".docker" / "bin"
    windows = Path(os.environ.get("ProgramFiles") or "C:/Program Files") / "Docker" / "Docker" / "resources" / "bin"
    return [home, Path("/Applications/Docker.app/Contents/Resources/bin"), Path("/usr/local/bin"), Path("/opt/homebrew/bin"), windows]


def _docker() -> str:
    docker = shutil.which("docker")
    if docker:
        return docker
    for folder in _usual_folders():
        found = shutil.which("docker", path=str(folder))
        if found:
            # Added at the end, so Docker's own helpers are found and nothing of the person's is replaced.
            os.environ["PATH"] = os.pathsep.join(part for part in (os.environ.get("PATH"), str(folder)) if part)
            return found
    raise flows.FlowStopped("Docker was not found. Install Docker Desktop, then type 'd' again. Or type 's' to skip.")


def check_docker() -> None:
    """Said as soon as Docker is chosen: installed, running, and with Compose."""
    docker = _docker()
    running = _run([docker, "info", "--format", "{{.ServerVersion}}"], timeout=60)
    if running.returncode or not running.stdout.strip():
        raise flows.FlowStopped("Docker is installed but not running. Start Docker Desktop, then type 'd' again. Or type 's' to skip.")
    if _run([docker, "compose", "version"], timeout=60).returncode:
        raise flows.FlowStopped("Docker Compose did not respond. Update Docker Desktop, then type 'd' again. Or type 's' to skip.")


def _compose(files: list[Path], args: list[str], *, cwd: Path, env: dict[str, str], project: str, timeout: int = 120) -> subprocess.CompletedProcess[str]:
    named = [part for file in files for part in ("-f", str(file))]
    return _run([_docker(), "compose", "-p", project, "--project-directory", str(cwd), *named, *args], cwd=cwd, env=env, timeout=timeout)


def _last_lines(text: str, count: int = 4) -> str:
    from model_selector.secrets import redact_text

    return redact_text("\n".join((text or "").strip().splitlines()[-count:]))[:600]


def _without(text: str, secrets: list[str]) -> str:
    from model_selector.secrets import redact_text

    return redact_text(text, secrets) if text else ""


def private_parts(value: str) -> list[str]:
    """The login value, and each secret inside it, as typed and as it looks inside JSON. Longest first."""
    parts = {value}
    words = value.split()
    if len(words) > 1:
        parts.add(" ".join(words[1:]))  # Without "Bearer", "Basic" and the like.
    for piece in re.split(r"[;,]", value):
        word = (piece.split() or [""])[-1]
        parts.add(word)
        if "=" in word.rstrip("="):
            parts.add(word.split("=", 1)[1].strip("\"'"))  # session=abc: the abc.
    if len(words) == 2 and words[0].lower() == "basic":
        try:
            pair = base64.b64decode(words[1], validate=True).decode("utf-8")
            parts |= {pair, pair.split(":", 1)[-1]}
        except (ValueError, UnicodeDecodeError):
            pass
    parts = {part for part in parts if len(part) >= 6 or (part == value and len(part) >= 3)}
    parts |= {json.dumps(part)[1:-1] for part in parts}
    return sorted(parts, key=len, reverse=True)


def hide(text: str, private: list[str]) -> str:
    """Short values are hidden only as whole words, so ordinary words are left as they are."""
    for part in private:
        if len(part) >= 8:
            text = text.replace(part, "[hidden]")
        else:
            text = re.sub(rf"(?<![A-Za-z0-9]){re.escape(part)}(?![A-Za-z0-9])", "[hidden]", text)
    return text


def _files(compose: Path) -> list[Path]:
    """The file, and the override file Compose would have added by itself."""
    found = [compose]
    if compose.stem in {"compose", "docker-compose"}:
        found += [path for ext in (".yml", ".yaml") if (path := compose.with_name(f"{compose.stem}.override{ext}")).is_file()]
    return found


def read_config(compose: Path, env: dict[str, str]) -> dict[str, Any]:
    done = _compose(_files(compose), ["config", "--format", "json"], cwd=compose.parent, env=env, project=_PROJECT)
    if done.returncode:
        raise flows.FlowStopped(f"Docker Compose could not read your file: {_last_lines(done.stderr)}")
    return json.loads(done.stdout)


def _inside(path: str, root: Path) -> bool:
    resolved = Path(path).resolve()
    return resolved == root.resolve() or resolved.is_relative_to(root.resolve())


def _allowed(path: str, base: Path, roots: list[Path]) -> bool:
    """In a repository (or its copy), the folder holding them, or a file lying directly in that folder."""
    resolved = Path(path).resolve()
    if resolved == base.resolve() or any(_inside(path, root) for root in roots):
        return True
    return resolved.parent == base.resolve() and resolved.is_file()


def unsafe_parts(config: dict[str, Any], base: Path, roots: list[Path] | None = None) -> list[str]:
    """Everything in the file that would reach outside what is copied."""
    roots = [base] if roots is None else roots
    found = []
    for kind in ("volumes", "networks"):
        for key, row in (config.get(kind) or {}).items():
            row = row or {}
            if row.get("external"):
                found.append(f"the {kind[:-1]} '{row.get('name') or key}' is shared (external)")
            if (row.get("driver_opts") or {}) and kind == "volumes":
                found.append(f"the volume '{key}' points somewhere on the computer or network (driver_opts)")
    for section in ("secrets", "configs"):
        for key, row in (config.get(section) or {}).items():
            if (row or {}).get("external") or ((row or {}).get("file") and not _allowed(row["file"], base, roots)):
                found.append(f"the {section[:-1]} '{key}' is outside your repositories")
    for name, service in (config.get("services") or {}).items():
        for setting in _NOT_ALLOWED:
            if service.get(setting):
                found.append(f"the service '{name}' uses '{setting}'")
        if str(service.get("network_mode") or "") not in ("", "none", "bridge"):
            found.append(f"the service '{name}' uses network_mode '{service['network_mode']}', which reaches your other work")
        for volume in service.get("volumes") or []:
            if volume.get("type") not in ("bind", "volume", "tmpfs"):
                found.append(f"the service '{name}' mounts something of type '{volume.get('type')}'")
            if volume.get("type") == "bind" and not _allowed(str(volume.get("source") or "/"), base, roots):
                found.append(f"the service '{name}' uses the folder {volume.get('source')}")
        build = service.get("build") or {}
        for context in [build.get("context"), *(build.get("additional_contexts") or {}).values()]:
            if context and "://" not in str(context) and not str(context).startswith("service:") and not _allowed(str(context), base, roots):
                found.append(f"the service '{name}' is built from {context}")
        if build.get("ssh") or build.get("privileged") or build.get("entitlements"):
            found.append(f"the build of '{name}' asks for access to this computer")
    return found


def _tagged(image: str) -> str:
    return image if ":" in image.rsplit("/", 1)[-1] or "@" in image else f"{image}:latest"


def mounted(service: dict[str, Any]) -> list[str]:
    build = service.get("build") or {}
    paths = [build.get("context")] if build.get("context") else []
    paths += [volume.get("source") for volume in service.get("volumes") or [] if volume.get("type") == "bind"]
    return [str(path) for path in paths if path and "://" not in str(path)]


def check_covers(config: dict[str, Any], patches: list[str], copies: list[Path]) -> None:
    """Every repository that changes must go into some service, or its changes would not run."""
    paths = [path for service in (config.get("services") or {}).values() for path in mounted(service)]
    missing = [copy.name for copy, patch in zip(copies, patches) if patch and not any(_inside(path, copy) or _inside(str(copy), Path(path)) for path in paths)]
    if missing:
        raise flows.FlowStopped(f"No service in your Compose file is built from {', '.join(missing)}, so its changes would not run.")


def env_file_values(folders: list[Path]) -> list[str]:
    """Every value written in a .env file that Compose may fill into the person's file."""
    found = []
    for folder in folders:
        try:
            lines = (folder / ".env").read_text(encoding="utf-8").splitlines()
        except (OSError, UnicodeDecodeError):
            continue
        for line in lines:
            _name, equals, value = line.strip().partition("=")
            if equals and not line.lstrip().startswith("#"):
                found.append(value.strip().strip("\"'"))
    return found


def isolated(
    config: dict[str, Any],
    base: Path,
    trace: Path,
    project: str,
    image_pythonpath: dict[str, str] | None = None,
    secrets: list[str] | None = None,
) -> tuple[dict[str, Any], dict[str, str]]:
    """The file used for the check, and the values Compose is given through its environment instead.

    No environment value or build argument is written to the file. Call only when `unsafe_parts` found nothing.
    """
    values: dict[str, str] = {}

    def held(value: Any) -> str:
        name = f"MODEL_SELECTOR_VALUE_{len(values) + 1}"
        values[name] = str(value).replace("$$", "$")  # `config` writes a real dollar sign twice.
        return f"${{{name}}}"

    result: dict[str, Any] = {key: value for key, value in config.items() if key != "name"}
    for kind in ("volumes", "networks"):
        result[kind] = {key: {k: v for k, v in (row or {}).items() if k != "name"} for key, row in (config.get(kind) or {}).items()}
    all_services = config.get("services") or {}
    built = {_tagged(service["image"]): name for name, service in all_services.items() if service.get("build") and service.get("image")}
    ours = {
        name
        for name, service in all_services.items()
        if service.get("build")
        or any(volume.get("type") == "bind" and Path(str(volume.get("source"))).is_dir() for volume in service.get("volumes") or [])
        or _tagged(str(service.get("image") or "x")) in built
    }
    services: dict[str, Any] = {}
    for name, service in all_services.items():
        row = {key: value for key, value in service.items() if key not in {"container_name", "pull_policy", "profiles", "env_file"}}
        given = dict(row.get("environment") or {})
        env: dict[str, Any] = {key: None if value is None else held(value) for key, value in given.items()}
        if name in ours:
            for key in _KEYS:  # Only the person's own services get model keys.
                if not given.get(key):
                    env[key] = None
        tracer = f"{_TRACE_DIR}:"
        have = given.get("PYTHONPATH") or (image_pythonpath or {}).get(name)
        env["PYTHONPATH"] = held(f"{tracer}{have}") if have else _TRACE_DIR
        env["PYTHONUNBUFFERED"] = "1"  # So a printed error is in the log when it is read.
        env["MODEL_SELECTOR_TRACE_OUT"] = f"{_TRACE_DIR}/calls"
        env["MODEL_SELECTOR_SERVICE"] = name
        row["environment"] = env
        row["volumes"] = [*(row.get("volumes") or []), {"type": "bind", "source": str(trace), "target": _TRACE_DIR}]
        if row.get("build"):
            build = {key: value for key, value in row["build"].items() if key not in {"tags", "cache_to", "cache_from"}}
            if isinstance(build.get("args"), dict):
                build["args"] = {key: None if value is None else held(value) for key, value in build["args"].items()}
            row["build"] = build
            row["image"] = f"{project}/{name}".lower()  # Never under a name the person already uses.
        elif row.get("image") and _tagged(row["image"]) in built:
            row["image"] = f"{project}/{built[_tagged(row['image'])]}".lower()
        services[name] = row
    result["services"] = services
    # Compose has already filled variables into commands, health checks, labels and the like.
    known = {value.replace("$", "$$"): name for name, value in values.items() if len(value) >= 6}
    for secret in secrets or []:
        if len(secret) >= 6 and secret.replace("$", "$$") not in known:
            known[secret.replace("$", "$$")] = held(secret)[2:-1]
    ordered = sorted(known, key=len, reverse=True)

    def cleared(item: Any) -> Any:
        if isinstance(item, dict):
            return {key: cleared(value) for key, value in item.items()}
        if isinstance(item, list):
            return [cleared(value) for value in item]
        if isinstance(item, str):
            for text in ordered:
                if text in item:
                    item = item.replace(text, f"${{{known[text]}}}")
        return item

    return cleared(result), values


def fingerprint(path: Path) -> str:
    try:
        return hashlib.sha256(path.read_bytes().replace(b"\r\n", b"\n")).hexdigest()
    except OSError:
        return ""


def read_trace(trace: Path) -> set[tuple[str, str]]:
    """(fingerprint of the file, function) for everything seen to run."""
    found = set()
    for path in (trace / "calls").glob("*.txt"):
        for line in path.read_text(encoding="utf-8", errors="replace").splitlines():
            mark, _, function = line.partition("\t")
            if mark and function:
                found.add((mark, function))
    return found


def what_ran(seen: set[tuple[str, str]], files: list[tuple[int, str]], repos: list[Path], copies: list[Path]) -> list[tuple[int, str, str]]:
    """Which of these files ran, as (repository number, file, function). Stops if an unchanged version of a changed file ran."""
    ran = []
    for number, file in files:
        now, before = fingerprint(copies[number] / file), fingerprint(repos[number] / file)
        if now != before and any(mark == before for mark, _function in seen):
            raise flows.FlowStopped(
                f"A service ran the old {file}, not the changed copy, so the changes were not tested. It may use an image that is already built."
            )
        ran += [(number, file, function) for mark, function in seen if now and mark == now]
    return ran


def busy_ports(ports: list[int]) -> list[int]:
    taken = []
    for port in sorted(set(ports)):
        for family, host in ((socket.AF_INET, "127.0.0.1"), (socket.AF_INET6, "::1")):
            try:
                with socket.socket(family) as probe:
                    probe.settimeout(1)
                    if probe.connect_ex((host, port)) == 0:
                        taken.append(port)
                        break
            except OSError:
                continue
    return taken


def published_ports(config: dict[str, Any]) -> list[int]:
    return [
        int(port["published"])
        for service in (config.get("services") or {}).values()
        for port in service.get("ports") or []
        if str(port.get("published") or "").isdigit()
    ]


def check_address(config: dict[str, Any], url: str) -> None:
    """The address must be one of these services, and nothing may be listening there before they start."""
    port = port_of(url)
    if port not in published_ports(config):
        raise flows.FlowStopped(f"Your Compose file does not publish port {port}, so {url} is not one of these services.")
    taken = busy_ports([port, *published_ports(config)])
    if taken:
        raise flows.FlowStopped(f"Port {', '.join(map(str, taken))} is already in use. Stop your running services (docker compose stop) and try again.")


class _NoRedirect(urllib.request.HTTPRedirectHandler):
    def redirect_request(self, *args: Any, **kwargs: Any) -> None:
        return None  # A redirect could take the input off this computer.


def _send(url: str, field: str, text: str, extra: dict[str, Any] | None = None, login: tuple[str, str] | None = None) -> dict[str, Any]:
    """One input, with another try when the service is busy or not yet listening."""
    body = json.dumps({**(extra or {}), field: text}).encode("utf-8") if field else text.encode("utf-8")
    headers = {"Content-Type": "application/json" if field else "text/plain"}
    private = private_parts(login[1]) if login else []
    if login:
        headers[login[0]] = login[1]  # Only ever to this computer: no redirect is followed and no proxy is used.
    waits = [float(x) for x in os.environ.get("MODEL_SELECTOR_FLOW_WAITS", "10,30,60").split(",") if x]
    opener = urllib.request.build_opener(urllib.request.ProxyHandler({}), _NoRedirect)  # Straight to this computer.
    for tries, wait in enumerate([*waits, None], start=1):
        request = urllib.request.Request(url, data=body, headers=headers, method="POST")
        started = time.monotonic()
        try:
            with opener.open(request, timeout=REPLY_S) as reply:  # nosec B310 - local_address allows only this computer
                row: dict[str, Any] = {"output": hide(reply.read(200_000).decode("utf-8", errors="replace"), private)}
        except urllib.error.HTTPError as exc:
            if exc.code in (429, 502, 503, 504) and wait is not None:
                time.sleep(wait)
                continue
            said = hide(exc.read(200_000).decode("utf-8", errors="replace"), private)
            row = {"error": f"HTTP {exc.code}: {_last_lines(said, 2)}"[:300], "turned_down": exc.code in (401, 403)}
            row["busy"] = exc.code in (429, 502, 503, 504)
            row["refused"] = exc.code in (401, 403)
        except (urllib.error.URLError, OSError, ValueError) as exc:
            if wait is not None:
                time.sleep(wait)
                continue
            # Not an answer from the model, so it must not be scored as one.
            row = {"error": hide(f"The address did not answer: {exc}", private)[:300], "busy": True}
        row["seconds"] = time.monotonic() - started
        row["tries"] = tries
        return row
    raise AssertionError("unreachable")


def _waits() -> list[float]:
    return [float(x) for x in os.environ.get("MODEL_SELECTOR_FLOW_WAITS", "10,30,60").split(",") if x]


def _try_input(
    url: str, field: str, text: str, new_log_lines: Callable[[], list[str]], **request: Any
) -> tuple[dict[str, Any], str]:
    """One input, and what the services logged while answering it.

    A service may catch a refused request and answer something else, or turn it into an error of its
    own. Neither must be scored as the model's work, so a busy service means the input is sent again.
    """
    tries = 0
    for wait in [*_waits(), None]:
        row = _send(url, field, text, **request)
        tries += int(row.get("tries") or 1)
        lines = new_log_lines()
        busy = next((line for line in lines if _BUSY_LOG.search(line)), "")
        if busy and wait is not None:
            time.sleep(wait)
            continue
        break
    row["tries"] = tries
    refused = next((line for line in lines if _REFUSED_LOG.search(line)), "")
    if busy:
        row.update(busy=True, error=_last_lines(busy, 1))
    elif refused:
        row.update(refused=True, error=_last_lines(refused, 1))
    said = next((line for line in lines if _MODEL_LOG.search(line) and not _BUSY_LOG.search(line) and not _REFUSED_LOG.search(line)), "")
    return row, _last_lines(said, 1) if said else ""


class ComposeFlow(flows.Flow):
    """The same search and judging, with the program run by Docker Compose."""

    def __init__(
        self, changes: list[Any], compose: Path, url: str, field: str, folder: Path, cfg: dict[str, Any],
        extra: dict[str, Any] | None = None, login: tuple[str, str] | None = None,
    ) -> None:
        super().__init__(changes, compose, "", "", folder, cfg)
        self.url, self.field = url, field
        self.request: dict[str, Any] = {name: value for name, value in (("extra", extra), ("login", login)) if value}
        # The login value, and the secrets inside it, are never shown, saved or judged.
        self.private = private_parts(login[1]) if login else []
        self.project = f"{_PROJECT}-{os.getpid()}"

    secrets: list[str] = []  # Never shown, if a log line quoted in a message holds one.

    def environment(self) -> dict[str, str]:
        return flows._environment([*self.repos, self.file.parent])

    def check_file(self) -> None:
        """Before anything is spent or started: the file can be isolated, and the address is one of its services."""
        config = read_config(self.file, self.environment())
        base = _base_of(self.file, self.repos)
        outside = unsafe_parts(config, base, self.repos)
        if outside:
            raise flows.FlowStopped(
                "The check only runs what it can keep apart from your other work, and in " + base.name + ":\n  " + "\n  ".join(outside[:6])
            )
        check_address(config, self.url)
        if not any(self.file.is_relative_to(repo) for repo in self.repos) and any(self.file.parent != repo.parent for repo in self.repos):
            raise flows.FlowStopped("Put the Compose file inside one of your repositories, or in the folder that holds them.")

    def _step_files(self) -> list[tuple[int, str]]:
        from model_selector.safe_pr import _sites

        found = {
            (number, str(site.get("file") or "").replace("\\", "/"))
            for number, changes in enumerate(self.changes)
            for task in changes._tasks
            for site in _sites(task)
            if str(site.get("file") or "").endswith(".py")
        }
        return sorted(found)

    def execute(self, patches: list[str], inputs: list[str]) -> dict[str, Any]:
        copies, compose = copy_stack(self.repos, patches, self.file, self.folder)
        base = copies[0].parent
        trace = Path(tempfile.mkdtemp(prefix="trace-", dir=self.folder))
        env = self.environment()
        files: list[Path] = []
        try:
            (trace / "calls").mkdir()
            for path in (trace, trace / "calls"):
                path.chmod(0o777)  # nosec B103 - a temporary folder the containers' own users must write to
            shutil.copyfile(Path(__file__).with_name("flow_trace.py"), trace / "sitecustomize.py")
            config = read_config(compose, env)
            outside = unsafe_parts(config, base, copies)
            if outside:
                raise flows.FlowStopped("The copied Compose file still reaches outside the copies: " + "; ".join(outside[:3]))
            check_covers(config, patches, copies)
            check_address(config, self.url)
            # Written outside the copies, so that no build can take it into an image.
            run_file = Path(tempfile.mkdtemp(dir=self.folder)) / "model-selector-run.json"
            files = [run_file]

            secrets = env_file_values([compose.parent, self.file.parent, *self.repos])
            secrets += [env.get(name, "") for name in _KEYS]
            self.secrets = [value for value in secrets if len(value) >= 6]

            def write(paths: dict[str, str]) -> None:
                made, values = isolated(config, base, trace, self.project, paths, secrets)
                self.secrets = sorted({*self.secrets, *[value for value in values.values() if len(value) >= 6]})
                run_file.write_text(json.dumps(made), encoding="utf-8")
                env.update(values)

            write({})
            self._compose(files, ["build"], compose, env, READY_S, "Your services did not build")
            paths = self._image_pythonpaths(config)
            if paths:  # Kept, as the tracer's folder is added in front of it.
                write(paths)
            self._compose(files, ["up", "-d", "--no-build", "--wait", "--wait-timeout", str(READY_S)], compose, env, READY_S + 300, "Your services did not start")
            self._wait_for_address()
            seen: Counter[str] = Counter()

            def new_log_lines() -> list[str]:
                text = self._compose(files, ["logs", "--no-color", "--timestamps"], compose, env, 300, "The services' logs could not be read").stdout
                now = Counter(text.splitlines())
                fresh = list((now - seen).elements())
                seen.update(now - seen)
                return [hide(line, self.private) for line in fresh]  # Before any line is cut short.

            new_log_lines()  # What was said while starting.
            results, model_error = [], ""
            for index, text in enumerate(inputs):
                for _ in range(flows.RUNS):
                    row, said = _try_input(self.url, self.field, text, new_log_lines, **self.request)
                    said = _without(said, self.secrets)
                    if row.get("turned_down"):
                        # The same login goes with every input, so there is no use sending the rest.
                        raise flows.FlowStopped(
                            f"Your service turned down the request ({row['error'].split(':')[0]}). "
                            "If it needs a login, check the header name and its value."
                        )
                    if row.get("error"):
                        row["error"] = _without(row["error"], self.secrets)
                    row["input"] = index
                    results.append(row)
                    model_error = said or model_error
            called = what_ran(read_trace(trace), self._step_files(), self.repos, copies)
            return {"results": results, "called": called, "leaked": [], "model_error": model_error}
        finally:
            try:
                if files:
                    self._remove(files, compose, env)
            finally:
                shutil.rmtree(base, ignore_errors=True)
                shutil.rmtree(trace, ignore_errors=True)

    def _compose(self, files: list[Path], args: list[str], compose: Path, env: dict[str, str], timeout: int, failed: str) -> subprocess.CompletedProcess[str]:
        done = _compose(files, args, cwd=compose.parent, env=env, project=self.project, timeout=timeout)
        if done.returncode:
            raise flows.FlowStopped(f"{failed}: {_without(_last_lines(hide(done.stderr or '', self.private), 6), self.secrets)}")
        return done

    def _image_pythonpaths(self, config: dict[str, Any]) -> dict[str, str]:
        services = config.get("services") or {}
        built = {_tagged(s["image"]): name for name, s in services.items() if s.get("build") and s.get("image")}
        found = {}
        for name, service in services.items():
            image = str(service.get("image") or "")
            if service.get("build"):
                image = f"{self.project}/{name}".lower()
            elif image and _tagged(image) in built:
                image = f"{self.project}/{built[_tagged(image)]}".lower()
            if not image:
                continue
            done = _run([_docker(), "image", "inspect", "--format", "{{json .Config.Env}}", image])
            for row in json.loads(done.stdout or "[]") or [] if done.returncode == 0 else []:
                if row.startswith("PYTHONPATH="):
                    found[name] = row.split("=", 1)[1]
        return found

    def _remove(self, files: list[Path], compose: Path, env: dict[str, str]) -> None:
        """Only this check's own project: its containers, volumes, networks and images all carry its name."""
        try:
            done = _compose(files, ["down", "--volumes", "--remove-orphans"], cwd=compose.parent, env=env, project=self.project, timeout=600)
            failed = done.returncode != 0
            listed = _run([_docker(), "images", "--format", "{{.Repository}}:{{.Tag}}"])
            ours = [name for name in listed.stdout.split() if name.startswith(self.project + "/")]
            if ours:
                _run([_docker(), "image", "rm", *ours], timeout=300)
        except flows.FlowStopped:
            failed = True
        if failed:
            print(f"The test services may still be running. Remove them with: docker compose -p {self.project} down --volumes", flush=True)
            if self.on_print:
                self.on_print()

    def _wait_for_address(self) -> None:
        """A container can be up before its server listens."""
        for _ in range(120):
            if busy_ports([port_of(self.url)]):
                return
            time.sleep(1)
        raise flows.FlowStopped(f"Nothing is listening at {shown_address(self.url)}. Check the address and the port your Compose file publishes.")


def _base_of(compose: Path, repos: list[Path]) -> Path:
    """The folder that may be used: the one holding the repositories and the Compose file."""
    folders = [str(repo.parent) for repo in repos] + [str(compose.parent)]
    common = Path(os.path.commonpath(folders))
    if len({repo.parent for repo in repos}) != 1:
        raise flows.FlowStopped("Put your repositories side by side in one folder, so the copies can be laid out the same way.")
    return repos[0].parent if compose.is_relative_to(repos[0].parent) else common


def copy_stack(repos: list[Path], patches: list[str], compose: Path, folder: Path) -> tuple[list[Path], Path]:
    """Copies of the repositories side by side, with the Compose file placed as it is placed now."""
    copies, _start = flows.copy_with(repos, patches, compose, folder)
    base = copies[0].parent
    for repo, copy in zip(repos, copies):
        if compose.is_relative_to(repo):
            return copies, copy / compose.relative_to(repo)
    # A Compose file beside the repositories: keep the files next to it, where its relative paths look.
    if any(compose.parent != repo.parent for repo in repos):
        raise flows.FlowStopped("Put the Compose file inside one of your repositories, or in the folder that holds them.")
    for path in compose.parent.iterdir():
        if path.is_file() and not (base / path.name).exists():
            shutil.copyfile(path, base / path.name)
    return copies, base / compose.name
