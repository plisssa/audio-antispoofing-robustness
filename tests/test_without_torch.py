import subprocess
import sys

CODE = """
import sys


class Blocker:
    def find_spec(self, name, path=None, target=None):
        if name.split(".")[0] == "torch":
            raise ModuleNotFoundError(name)


sys.meta_path.insert(0, Blocker())
sys.argv = ["adfd", "list"]
from adfd.cli import main

main()
"""


def test_commands_start_without_torch():
    result = subprocess.run([sys.executable, "-c", CODE], capture_output=True, text=True)
    assert result.returncode == 0, result.stderr
    assert "aasist" in result.stdout
