"""Several repositories get one pull request each. With one repository nothing is different.

The git repositories and their remotes are real folders. `gh` and the service are stand-ins.
"""

from __future__ import annotations

import json
import subprocess
from pathlib import Path

import pytest

from model_selector import callguard, modes, pr_screen
from model_selector.call_groups import group_calls, review_lines
from model_selector.config import dump_yaml
from model_selector.repo_changes import prepare_all
from model_selector.repos import match_repo, repo_folders, repo_labels
from model_selector.report.page import render_page
from model_selector.scanners.scan import scan_repo, scan_repos

SORT = '''from openai import OpenAI

client = OpenAI()


def triage(text):
    return client.chat.completions.create(
        model="openai/gpt-4o",
        messages=[{"role": "user", "content": "Sort the message. " + text}],
    ).choices[0].message.content
'''
REFUND = SORT.replace("Sort the message. ", "Is a refund allowed? Answer Yes or No. ")
NEW = "meta-llama/llama-3.1-8b-instruct"


@pytest.fixture
def sent(monkeypatch):
    calls: list[dict] = []

    def fake_post(url, headers, payload, timeout=None):
        callguard.authorize_call(model="gateway", provider="gateway")
        calls.append(payload)
        if url.endswith("/decisions"):
            return {"answers": {"decision": {"type": "noul", "noul": 0.9}}, "usage": {"input_tokens": 9, "output_tokens": 0, "cost": 0.01}}
        return {"choices": [{"message": {"content": "yes"}, "finish_reason": "stop"}], "usage": {"cost": 0.01}}

    monkeypatch.setattr("model_selector.providers.http_util.post_json", fake_post)
    monkeypatch.setattr("model_selector.catalog.load.public_openrouter_models", lambda: {})
    monkeypatch.setenv("OPENROUTER_API_KEY", "or-test-key")
    callguard.record_approval("plan", {})
    callguard.set_spend_cap(1.0)
    return calls


@pytest.fixture
def gh(monkeypatch):
    """Stands in for GitHub's command line tool. A repository named in `broken` refuses."""
    state = {"calls": [], "broken": set()}

    def run_gh(args, *, cwd):
        origin = _git(cwd, "remote", "get-url", "origin").strip()
        name = Path(origin).name.removesuffix(".git")
        state["calls"].append({"name": name, "args": args, "body": Path(args[args.index("--body-file") + 1]).read_text(encoding="utf-8")})
        if name in state["broken"]:
            return subprocess.CompletedProcess(args, 1, "", "no")
        return subprocess.CompletedProcess(args, 0, f"https://github.com/acme/{name}/pull/7\n", "")

    monkeypatch.setattr("model_selector.safesubprocess.run_gh", run_gh)
    return state


def _git(cwd: Path, *args: str) -> str:
    return subprocess.run(["git", *args], cwd=cwd, check=True, capture_output=True, text=True).stdout


def _repo(folder: Path, files: dict[str, str], *, remote: str = "", git: bool = True) -> Path:
    folder.mkdir(parents=True)
    for name, text in files.items():
        (folder / name).parent.mkdir(parents=True, exist_ok=True)
        (folder / name).write_text(text, encoding="utf-8", newline="\n")
    if git:
        origin = folder.parent / "remotes" / f"{remote or folder.name}.git"
        origin.mkdir(parents=True)
        _git(origin, "init", "-q", "--bare")
        for args in (["init", "-q", "-b", "main"], ["config", "user.name", "T"], ["config", "user.email", "t@example.com"], ["config", "core.autocrlf", "false"], ["add", "."], ["commit", "-qm", "init"], ["remote", "add", "origin", str(origin)]):
            _git(folder, *args)
        _git(folder, "push", "-q", "origin", "main")
    return folder


def _remote(repo: Path) -> Path:
    return Path(_git(repo, "remote", "get-url", "origin").strip())


def _task(step_id: str, name: str, *repos: Path, file: str = "app.py", model: str = NEW, **pick) -> dict:
    sites = [site.to_dict() for repo in repos for site in scan_repo(repo) if site.file == file]
    assert len(sites) == len(repos)
    return {
        "task_id": step_id,
        "group_name": name,
        "task_type": "yes_no",
        "pick": {"model": model, "provider": "openrouter", "tier": "small", **pick},
        "evidence": {"call_sites": sites},
    }


def _finished(tmp_path: Path, *tasks: dict) -> tuple[dict, Path, Path]:
    out = tmp_path / "out"
    path = out / "model-decisions.yaml"
    dump_yaml(path, {"version": 1, "kind": "model-decisions", "tasks": list(tasks)})
    return {"decisions": list(tasks), "budget": {"spent_usd": 0.5}}, out, path


def _answer(monkeypatch, *answers: str) -> None:
    waiting = iter(answers)
    monkeypatch.setattr("model_selector.interactive.stdin_is_interactive", lambda: True)
    monkeypatch.setattr("model_selector.interactive.ask", lambda *a, **k: next(waiting))


def _branches(repo: Path) -> list[str]:
    return _git(_remote(repo), "for-each-ref", "--format=%(refname:short)", "refs/heads").split()


BRANCH = "model-selector/apply-decisions"


def _pushed(repo: Path, file: str = "app.py", branch: str = BRANCH) -> str:
    return _git(_remote(repo), "show", f"{branch}:{file}")


# --- one repository ------------------------------------------------------------------

LINE = "─" * 60
# Recorded from version 0.1.1, before several repositories were handled.
ONE_REPO_SCREEN = f"""

{LINE}
What next?

  • Type 'p' to prepare a pull request with these model changes
  • Type 'n' to stop


{LINE}
Checking the changes
Trying each change…


{LINE}
Pull request
  ✓ 1. Sort message: GPT-4o → Llama 3.1 8B Instruct
        requests will go to OpenRouter instead of OpenAI
  ✗ 2. Refund allowed: left out. The best model is the one it already uses, so nothing changes.

  • Type 'y' to open the pull request with 1 step
  • Type a number, like '2', to leave a step out, or put it back
  • Type 'v' to view the code changes
  • Type 'n' to stop
  - 1. Sort message: left out by you
  ✗ 2. Refund allowed: left out. The best model is the one it already uses, so nothing changes.

  • Type a number, like '2', to leave a step out, or put it back
  • Type 'v' to view the code changes
  • Type 'n' to stop
  ✓ 1. Sort message: GPT-4o → Llama 3.1 8B Instruct
        requests will go to OpenRouter instead of OpenAI
  ✗ 2. Refund allowed: left out. The best model is the one it already uses, so nothing changes.

  • Type 'y' to open the pull request with 1 step
  • Type a number, like '2', to leave a step out, or put it back
  • Type 'v' to view the code changes
  • Type 'n' to stop
✓ List accepted: 1 change
Creating the branch with 1 change…
Pushing it to GitHub…
Opening the pull request…


{LINE}
Pull request opened

Your request is now completed.

  Pull request : https://github.com/acme/support-bot/pull/7
                 1 change. Review it before merging.
  Your report  : <tmp>/out/report.html
  Total spent  : $0.51

  • Type 'o' to open the report
  • Type 'n' to finish
"""
ONE_REPO_FILES = ["adapters/review-worktree", "model-decisions.yaml", "pr/changes.patch", "pr/pr-body.md", "pr/pr-title.txt"]
ONE_REPO_BODY = """This pull request changes which model each step below uses, and where its request is sent.

## What changes

### Sort message

- Model: `openai/gpt-4o` to `meta-llama/llama-3.1-8b-instruct`
- Sent to: OpenRouter (before: OpenAI)
- File: `app.py`
- Needs: `OPENROUTER_API_KEY`
- A test request worked.

## Before you merge

Set these where the app runs. No key is stored in the code.

- `OPENROUTER_API_KEY`: your OpenRouter key

## Left out

- Refund allowed: The best model is the one it already uses, so nothing changes.

The full report is saved with the run.
"""
ONE_REPO_REPORT = (
    "for a pull request: 1 change</b><ul><li><b>1. Sort message</b>: GPT-4o → <b>Llama 3.1 8B Instruct</b> <small>(app.py)</small></li></ul>"
    "Type <code>p</code> in the terminal to prepare it. Each change is tried with one small request first, and left out if that fails. Review the test cases below first.</div>"
)


def _files(out: Path) -> list[str]:
    tree = out / "adapters" / "review-worktree"
    found = [path.relative_to(out).as_posix() for path in out.rglob("*") if path.is_file() and tree not in path.parents]
    return sorted([*found, *(["adapters/review-worktree"] if tree.is_dir() else [])])


@pytest.mark.parametrize("as_list", [True, False])
def test_one_repository_is_unchanged(tmp_path, sent, gh, monkeypatch, capsys, as_list):
    repo = _repo(tmp_path / "support-bot", {"app.py": SORT, "refund.py": REFUND})
    run, out, path = _finished(tmp_path, _task("sort", "Sort message", repo), _task("refund", "Refund allowed", repo, file="refund.py", model="openai/gpt-4o"))
    given = [repo] if as_list else repo
    modes._note_offered_changes(run, given, path)
    assert set(run["pull_request"]) == {"repo", "steps"}
    box = render_page(run, title="t").split("<div class='box'><b>Ready")[1].split("<h2>")[0]
    assert box.strip() == ONE_REPO_REPORT
    _answer(monkeypatch, "p", "1", "1", "y", "n")
    capsys.readouterr()
    modes._offer_pull_request(run, repo=given, out_dir=out, decisions_path=path)
    shown = capsys.readouterr().out.replace(str(tmp_path), "<tmp>").replace("\\", "/")
    assert shown == ONE_REPO_SCREEN
    assert _files(out) == ONE_REPO_FILES
    assert gh["calls"][0]["body"] == ONE_REPO_BODY and gh["calls"][0]["args"][:4] == ["pr", "create", "--title", "Use the models that met the targets"]
    assert len(sent) == 1 and _branches(repo) == ["main", BRANCH]


# --- several repositories ------------------------------------------------------------


def _two(tmp_path: Path) -> tuple[Path, Path]:
    """Two services with the same file, function and line, that ask different things."""
    return _repo(tmp_path / "support-bot", {"app.py": SORT}), _repo(tmp_path / "orders-service", {"app.py": REFUND})


def test_each_repository_gets_its_own_pull_request(tmp_path, sent, gh, monkeypatch, capsys):
    support, orders = _two(tmp_path)
    run, out, path = _finished(tmp_path, _task("group_1", "Sort message", support), _task("group_2", "Refund allowed", orders))
    before = _git(support, "status", "--porcelain", "-b"), _git(orders, "status", "--porcelain", "-b")
    _answer(monkeypatch, "p", "v", "y", "n")
    modes._offer_pull_request(run, repo=[support, orders], out_dir=out, decisions_path=path)
    text = capsys.readouterr().out
    assert """
Pull requests

  support-bot
  ✓ 1. Sort message: GPT-4o → Llama 3.1 8B Instruct
        requests will go to OpenRouter instead of OpenAI
  orders-service
  ✓ 2. Refund allowed: GPT-4o → Llama 3.1 8B Instruct
        requests will go to OpenRouter instead of OpenAI

  • Type 'y' to open 2 pull requests, one in each repo
  • Type a number, like '2', to leave a step out, or put it back
  • Type 'v' to view the code changes
  • Type 'n' to stop
""" in text
    code = text.split("Code changes")[1].split("Type 'y'")[0]
    assert code.index("support-bot") < code.index("Sort the message") < code.index("orders-service") < code.index("Is a refund")
    ending = text.split("Pull requests opened")[1]
    assert "https://github.com/acme/support-bot/pull/7" in ending and "https://github.com/acme/orders-service/pull/7" in ending
    assert ending.count("Total spent") == 1 and "$0.52" in ending  # 0.50 before, and two test requests at a cent.
    for repo, own, other in ((support, "Sort the message", "Is a refund"), (orders, "Is a refund", "Sort the message")):
        changed = _pushed(repo)
        assert own in changed and other not in changed and NEW in changed and "gpt-4o" not in changed
        assert _branches(repo) == ["main", BRANCH]
    assert before == (_git(support, "status", "--porcelain", "-b"), _git(orders, "status", "--porcelain", "-b"))
    first, second = (call["body"] for call in gh["calls"])
    assert "Sort message" in first and "Refund allowed" not in first
    assert "Refund allowed" in second and "Sort message" not in second


def test_nothing_is_pushed_without_a_yes(tmp_path, sent, gh, monkeypatch, capsys):
    support, orders = _two(tmp_path)
    run, out, path = _finished(tmp_path, _task("a", "Sort message", support), _task("b", "Refund allowed", orders))
    _answer(monkeypatch, "2", "n")
    pr_screen.offer(run, repo=[support, orders], out_dir=out, decisions_path=path, chosen=True)
    text = capsys.readouterr().out
    assert "  - 2. Refund allowed: left out by you" in text and "Type 'y' to open 1 pull request, in support-bot" in text
    assert _branches(support) == _branches(orders) == ["main"] and gh["calls"] == []
    _answer(monkeypatch, "n")
    pr_screen.offer(run, repo=[support, orders], out_dir=out, decisions_path=path)
    assert len(sent) == 2  # Nothing is tried out before a pull request is asked for.


@pytest.mark.parametrize("what", ["gh", "push", "identity"])
def test_a_failure_in_one_repository_does_not_stop_the_other(tmp_path, sent, gh, monkeypatch, capsys, what):
    support, orders = _two(tmp_path)
    if what == "gh":
        gh["broken"].add("support-bot")
    elif what == "push":
        hook = _remote(support) / "hooks" / "pre-receive"
        hook.write_text("#!/bin/sh\necho 'main office says no' >&2\nexit 1\n", encoding="utf-8", newline="\n")
        hook.chmod(0o755)
    else:
        _git(support, "config", "user.name", "")
    run, out, path = _finished(tmp_path, _task("a", "Sort message", support), _task("b", "Refund allowed", orders))
    _answer(monkeypatch, "y", "n")
    pr_screen.offer(run, repo=[support, orders], out_dir=out, decisions_path=path, chosen=True)
    ending = capsys.readouterr().out.split("\nPull request opened\n")[1]
    assert "1 of 2 pull requests opened" in ending and "request is now completed" not in ending
    assert "orders-service : https://github.com/acme/orders-service/pull/7" in ending
    assert "support-bot    : No pull request." in ending
    if what == "identity":
        assert "Set your git name and email" in ending and "gh pr create" not in ending
        return
    tree = out / "repos" / "support-bot" / "adapters" / "review-worktree"
    assert f'cd "{tree}"' in ending and f"git push -u origin {BRANCH}" in ending and "gh pr create" in ending
    assert ("main office says no" in ending) == (what == "push")
    assert (BRANCH in _branches(support)) == (what == "gh")
    assert _git(tree, "status", "--porcelain") == "" and NEW in (tree / "app.py").read_text(encoding="utf-8")  # The commands work from here.


def test_a_step_in_two_repositories_changes_each_ones_own_calls(tmp_path, sent, gh, monkeypatch, capsys):
    support = _repo(tmp_path / "support-bot", {"app.py": SORT})
    orders = _repo(tmp_path / "orders-service", {"app.py": SORT, "tests/test_app.py": "import app\n"})
    run, out, path = _finished(tmp_path, _task("sort", "Sort message", support, orders))
    modes._note_offered_changes(run, [support, orders], path)
    assert sent == []
    page = render_page(run, title="t")
    assert "Ready for a pull request: 2 changes in 2 repos" in page and "1 of 1 steps have" in page
    assert "support-bot/app.py, orders-service/app.py" in page
    _answer(monkeypatch, "y", "n")
    pr_screen.offer(run, repo=[support, orders], out_dir=out, decisions_path=path, chosen=True)
    text = capsys.readouterr().out
    assert "✓ 1. Sort message" in text and "✓ 2. Sort message" in text
    assert len(sent) == 1 and "$0.51" in text  # The same request is sent and counted once.
    assert NEW in _pushed(support) and NEW in _pushed(orders)


def test_each_pull_request_works_by_itself(tmp_path, sent, gh, monkeypatch, capsys):
    """New files, keys and test warnings belong to one repository only."""
    support = _repo(tmp_path / "support-bot", {"app.py": REFUND, "tests/test_app.py": "import app\n"})
    orders = _repo(tmp_path / "orders-service", {"app.py": REFUND.replace("refund", "return"), "test_other.py": "x = 1\n"})
    chat = _repo(tmp_path / "chat", {"app.py": SORT, "tests/test_app.py": "import app\n"})
    decision = {"model": "liquid/d1.3", "tier": "decision"}
    run, out, path = _finished(
        tmp_path, _task("a", "Refund allowed", support, **decision), _task("b", "Return allowed", orders, **decision), _task("c", "Sort message", chat)
    )
    _answer(monkeypatch, "y", "n")
    pr_screen.offer(run, repo=[support, orders, chat], out_dir=out, decisions_path=path, chosen=True)
    screen = capsys.readouterr().out
    assert screen.count("use this code; if they fake") == 1
    bodies = {call["name"]: call["body"] for call in gh["calls"]}
    for repo in (support, orders):
        compile(_pushed(repo), "app.py", "exec")
        assert "from ask_decision import" in _pushed(repo) and "urllib" in _pushed(repo, "ask_decision.py")
        assert "ask_decision.py" in bodies[repo.name] and "`OPENROUTER_API_KEY`" in bodies[repo.name]
    assert "Check your tests" in bodies["support-bot"] and "Check your tests" not in bodies["orders-service"]
    assert "ask_decision" not in bodies["chat"] and "ask_decision" not in _git(_remote(chat), "ls-tree", "-r", "--name-only", BRANCH)


def test_a_folder_without_git_or_changes_is_said_plainly(tmp_path, sent, gh, monkeypatch, capsys):
    support, orders = _two(tmp_path)
    plain = _repo(tmp_path / "plain", {"app.py": SORT.replace("Sort", "Rank")}, git=False)
    empty = _repo(tmp_path / "empty", {"readme.txt": "x"})
    run, out, path = _finished(
        tmp_path, _task("a", "Sort message", support), _task("b", "Refund allowed", orders, model="openai/gpt-4o"), _task("c", "Rank", plain)
    )
    repos = [support, orders, plain, empty]
    modes._note_offered_changes(run, repos, path)
    page = render_page(run, title="t")
    assert "Ready for a pull request: 1 change in 1 repo<" in page and "No changes in:</b> orders-service, empty" in page
    assert "change the code yourself: 1<" in page and "not a git repository" in page
    _answer(monkeypatch, "y", "n")
    pr_screen.offer(run, repo=repos, out_dir=out, decisions_path=path, chosen=True)
    text = capsys.readouterr().out
    assert "✗ 2. Refund allowed: left out. The best model is the one it already uses, so nothing changes." in text
    assert "✗ 3. Rank: left out. This folder is not a git repository, so no pull request can be opened here." in text
    assert "  empty\n  No step in this repository was tested, so nothing changes here." in text
    assert "Type 'y' to open 1 pull request, in support-bot" in text and "\nPull request opened\n" in text
    assert len(sent) == 1 and len(gh["calls"]) == 1


def test_repositories_with_the_same_folder_name_stay_apart(tmp_path, sent, gh, monkeypatch, capsys):
    one = _repo(tmp_path / "team-a" / "service", {"app.py": SORT}, remote="a-service")
    two = _repo(tmp_path / "team-b" / "service", {"app.py": REFUND}, remote="b-service")
    _git(two, "push", "-q", "origin", f"main:{BRANCH}")  # An earlier pull request is still open here.
    run, out, path = _finished(tmp_path, _task("a", "Sort message", one), _task("b", "Refund allowed", two))
    _answer(monkeypatch, "y", "n")
    pr_screen.offer(run, repo=[one, two], out_dir=out, decisions_path=path, chosen=True)
    text = capsys.readouterr().out
    assert "  team-a/service\n  ✓ 1. Sort message" in text and "  team-b/service\n  ✓ 2. Refund allowed" in text
    assert "team-a/service : https://github.com/acme/a-service/pull/7" in text
    assert "Sort the message" in _pushed(one) and NEW in _pushed(two, branch=f"{BRANCH}-2") and "gpt-4o" in _pushed(two)
    assert sorted(path.name for path in (out / "repos").iterdir()) == ["team-a-service", "team-b-service"]


def test_the_report_and_the_screen_agree(tmp_path, sent):
    support, orders = _two(tmp_path)
    run, _out, path = _finished(tmp_path, _task("a", "Sort message", support), _task("b", "Refund allowed", orders))
    modes._note_offered_changes(run, [support, orders], path)
    assert sent == []
    json.dumps(run["pull_request"])
    page = render_page(run, title="t")
    ready = page.split("Ready for a pull request: 2 changes in 2 repos")[1].split("</div>")[0]
    assert ready.index("support-bot") < ready.index("1. Sort message") < ready.index("orders-service") < ready.index("2. Refund allowed")
    lines, numbers = pr_screen.repo_screen(prepare_all(run, [support, orders], decisions_path=path), set())
    assert sum(step.offered for _repo, step in numbers.values()) == 2 and "Not in any" not in "\n".join(lines)


def test_a_step_with_no_recorded_or_an_unclear_place_is_left_out(tmp_path, sent):
    support, orders = _two(tmp_path)
    nowhere, unclear = _task("zzz", "Nowhere", support), _task("b", "Unclear", support)
    nowhere["evidence"]["call_sites"] = []
    unclear["evidence"]["call_sites"][0]["repo"] = ""  # Written by hand in the config; both have app.py.
    everything = prepare_all({"decisions": [nowhere, unclear]}, [support, orders])
    assert [step.offered for step in everything.unplaced] == [False, False] and sent == []
    assert "did not find the call" in everything.unplaced[0].reason and "which repository" in everything.unplaced[1].reason


# --- finding and grouping the calls ---------------------------------------------------


def test_the_same_file_and_function_names_are_not_mixed_up(tmp_path):
    support, orders = _two(tmp_path)
    repos = [support, orders]
    sites = scan_repos(repos)
    for drafted in (None, [{"name": "Triage", "calls": [{"file": "app.py", "function": "triage", "line": 7}]}]):
        groups = group_calls(sites, repos, {}, drafted)
        assert [group["name"] for group in groups] == ["Handle triage (support-bot)", "Handle triage (orders-service)"]
        tasks = modes._tasks_from_groups({"groups": groups}, sites)
        assert [[site["repo"] for site in task.call_sites] for task in tasks] == [[str(support)], [str(orders)]]
        assert "Sort" in tasks[0].prompt and "refund" not in tasks[0].prompt and "refund" in tasks[1].prompt
    screen = "\n".join(review_lines(groups, call_count=2, agent_count=2, width=90))
    assert "  1. Handle triage (support-bot)\n  2. Handle triage (orders-service)" in screen
    assert [task.id for task in modes._tasks_from_sites(sites)] == ["app-support-bot", "app-orders-service"]


def test_the_same_question_in_two_repositories_stays_one_step(tmp_path):
    repos = [_repo(tmp_path / name, {"app.py": SORT}, git=False) for name in ("a", "b")]
    sites = scan_repos(repos)
    groups = group_calls(sites, repos, {})
    assert len(groups) == 1 and groups[0]["shared"]
    task = modes._tasks_from_groups({"groups": groups}, sites)[0]
    assert [site["repo"] for site in task.call_sites] == [str(repo) for repo in repos]


def test_a_path_full_of_digits_still_names_its_repository(tmp_path, sent):
    from model_selector.pii import scrub

    support = _repo(tmp_path / "102173940572" / "support-bot", {"app.py": SORT}, git=False)
    orders = _repo(tmp_path / "102173940572" / "orders-service", {"app.py": REFUND}, git=False)
    stored = scrub(str(orders))
    assert stored != str(orders) and match_repo(stored, [support, orders]) == orders
    task = _task("b", "Refund allowed", orders)
    task["evidence"]["call_sites"][0]["repo"] = stored
    parts = prepare_all({"decisions": [task]}, [support, orders], check=False).repos
    assert [len(part.changes.steps) for part in parts] == [0, 1]
    assert match_repo(scrub(str(tmp_path / "9876543210")), [tmp_path / "9876543210", tmp_path / "9876543211"]) is None


def test_labels_and_folders():
    paths = [Path("/x/a/service"), Path("/y/a/service"), Path("/x/bot")]
    assert list(repo_labels(paths).values()) == ["x/a/service", "y/a/service", "bot"]
    assert list(repo_folders([Path("/x/a/b-c"), Path("/a-b/c"), Path("/q/c")]).values()) == ["b-c", "a-b-c", "q-c"]


AUDIT_CONFIG = {"budget_usd": 1, "ranking": {"priority": "accuracy", "limits": {"accuracy": "soft", "cost": "soft", "latency": "soft"}}, "targets": {"default": {"accuracy": 0.5, "latency_ms": 2000}}}


def test_an_audit_of_two_repositories_saves_where_each_call_is(tmp_path, monkeypatch):
    support, orders = _two(tmp_path)
    monkeypatch.chdir(tmp_path)
    config = tmp_path / "model-selector.yaml"
    config.write_text(json.dumps(AUDIT_CONFIG), encoding="utf-8")
    done = modes.audit([support, orders], out_dir=tmp_path / "out", config_path=config, offline=True, confirm_yes=True)
    saved = json.loads((tmp_path / "out" / "run.json").read_text(encoding="utf-8"))
    homes = {task["task_id"]: [site["repo"] for site in task["evidence"]["call_sites"]] for task in saved["decisions"]}
    assert homes == {"app-support-bot": [str(support)], "app-orders-service": [str(orders)]}
    noted = {row["label"]: [step["step_id"] for step in row["steps"]] for row in saved["pull_request"]["repos"]}
    assert noted == {"support-bot": ["app-support-bot"], "orders-service": ["app-orders-service"]}
    patch = Path(done["adapters"]["code"]).read_text(encoding="utf-8")
    assert patch.count("+++ b/app.py") <= 1  # The patch for the first repository holds only its own call.


def test_another_round_updates_the_list_for_every_repository(tmp_path, monkeypatch):
    from model_selector.models import EvalCase, TaskSpec

    support, orders = _two(tmp_path)
    kept, missed = _task("a", "Sort message", support), _task("b", "Refund allowed", orders)
    missed["pick"] = {}
    run, out, path = _finished(tmp_path, kept, missed)
    run["decision_objects"] = []
    modes._note_offered_changes(run, [support, orders], path)
    task = TaskSpec(id="b", name="Refund allowed", task_type="yes_no", grader="yes_no", call_sites=missed["evidence"]["call_sites"])
    cases = {"b": [EvalCase(id=f"c{i}", task_id="b", input=f"case {i}", expected="Yes", source="imported") for i in range(4)]}
    cfg = {"budget_usd": 5.0, "quality_bar": 0.0, "latency_budget_ms": 1e6, "judge_model": "mock-judge", "provider": "mock", "ranking": AUDIT_CONFIG["ranking"]}
    _answer(monkeypatch, "y")
    modes._start_another_round(run, cfg, [missed], tasks=[task], cases_by_task=cases, test_plan={}, out_dir=out, offline=True)
    noted = {row["label"]: [step["new_model"] for step in row["steps"]] for row in run["pull_request"]["repos"]}
    assert noted["orders-service"] == ["mock-frontier"]


def test_apply_open_pr_keeps_repositories_apart(tmp_path, sent, gh):
    from model_selector.gates import configure

    one = _repo(tmp_path / "team-a" / "service", {"app.py": SORT})
    two = _repo(tmp_path / "team-b" / "service", {"app.py": REFUND})
    _run, out, path = _finished(tmp_path, _task("group_1", "Sort message", one), _task("group_2", "Refund allowed", two))
    configure(flags={"write", "pr"}, approver="t", audit_path=tmp_path / "a.jsonl")
    written = modes.apply(path, out_dir=out, repo=[one, two], open_pr=True)
    assert written["pull_request"].count("has the patch committed") == 2
    for repo, own in ((one, "Sort the message"), (two, "Is a refund")):
        changed = _git(repo, "show", f"{BRANCH}:app.py")
        assert own in changed and NEW in changed
