"""Fetch the LivePortrait code at the tested commit. Model weights download on first use."""
import subprocess
from pathlib import Path
d = Path(__file__).resolve().parent.parent / "third_party" / "LivePortrait"
if not d.exists():
    d.parent.mkdir(exist_ok=True)
    subprocess.check_call(["git", "clone", "https://github.com/KwaiVGI/LivePortrait.git", str(d)])
subprocess.check_call(["git", "-C", str(d), "checkout", "--quiet", "9b294b3d0536135442ea73cb01e6cb3ca7029dd3"])
print("ready:", d)
