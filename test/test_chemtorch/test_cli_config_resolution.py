"""
Check that the ``chemtorch`` CLI finds its built-in configs when run outside
the repository, as it is after ``pip install chemtorch``.

``--cfg job`` makes Hydra compose and print the config without running
anything, so these tests need no data.
"""
import subprocess
import sys
from pathlib import Path

import pytest

CHEMTORCH_CLI = Path(sys.executable).parent / "chemtorch"

# Each call starts a fresh process that imports torch (~10 s), so these run
# with the integration tests rather than the fast unit tests.
pytestmark = pytest.mark.integration


def run_cli(args, cwd):
    return subprocess.run(
        [str(CHEMTORCH_CLI), *args, "--cfg", "job"],
        cwd=cwd,
        capture_output=True,
        text=True,
        timeout=300,
    )


def test_builtin_experiment_resolves_outside_repo(tmp_path):
    result = run_cli(["+experiment=graph"], cwd=tmp_path)
    assert result.returncode == 0, result.stderr
    assert "\nmodel:" in result.stdout


def test_user_config_dir_extends_builtin_configs(tmp_path):
    experiment_dir = tmp_path / "my_conf" / "experiment"
    experiment_dir.mkdir(parents=True)
    (experiment_dir / "my_experiment.yaml").write_text(
        "# @package _global_\n"
        "defaults:\n"
        "  - graph\n"
        "  - _self_\n"
        "run_name: my_custom_run\n"
    )
    result = run_cli(["-cd=my_conf", "+experiment=my_experiment"], cwd=tmp_path)
    assert result.returncode == 0, result.stderr
    assert "run_name: my_custom_run" in result.stdout
    assert "\nmodel:" in result.stdout
