"""Tests for .github/workflows/tests.yml: it runs dabbler.yaml's suites.

Both files are read as text, line by line, so the test needs no YAML
library: each suite's `command:` in dabbler.yaml, and each step's `run:` in
the workflow.

RUN (from the repository root):
  python -X utf8 -m pytest -q tools/test_ci_workflow.py
"""
import os
import re

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
INSTALL = 'python -m pip install -r requirements-dev.txt'


def _values(path, key):
    """Every `key: value` line's value in the file, in order."""
    pattern = re.compile(r'^\s*(?:-\s+)?' + key + r':\s*(\S.*?)\s*$')
    with open(os.path.join(ROOT, path), encoding='utf-8') as f:
        return [m.group(1) for m in map(pattern.match, f) if m]


def _suites():
    """(name, command) of each suite in dabbler.yaml, in order."""
    names = _values('dabbler.yaml', 'name')
    commands = _values('dabbler.yaml', 'command')
    assert len(names) == len(commands), 'every suite has one name and one command'
    return list(zip(names, commands))


def test_workflow_runs_each_suite_command_after_the_install():
    runs = _values('.github/workflows/tests.yml', 'run')
    assert runs == [INSTALL] + [command for _, command in _suites()]


def test_workflow_names_each_suite_step_after_its_suite():
    steps = _values('.github/workflows/tests.yml', 'name')
    # The workflow's own name, then the install step, then one per suite.
    assert steps[2:] == [name for name, _ in _suites()]


def test_this_file_is_a_suite():
    assert ('ci-workflow', 'python -X utf8 -m pytest -q tools/test_ci_workflow.py') in _suites()


def test_workflow_runs_on_pull_requests_and_pushes_to_main():
    with open(os.path.join(ROOT, '.github/workflows/tests.yml'), encoding='utf-8') as f:
        text = f.read()
    assert re.search(r'^on:\n  pull_request:\n  push:\n    branches: \[main\]$', text, re.M)
