"""
Upload the input files in capture_files/ to the shared Google Drive folder.

    python experiments/upload_inputs.py

The first run downloads rclone (a free upload tool) and opens your browser to
sign in to Google. Later runs reuse that sign-in. Files already on Drive and
unchanged are skipped, so it is safe to run again if it is interrupted. At the
end it compares every file's checksum with the copy on Drive.

rclone asks Google for access to your whole Drive, because the narrower
permission cannot write to a folder rclone did not create. This script only
adds or updates the input files in that one folder; it never deletes anything.
The sign-in is kept in ~/.config/nam96/. To undo it, delete that directory and
remove rclone at https://myaccount.google.com/connections.
"""

import argparse
import hashlib
import io
import os
import platform
import shutil
import subprocess
import sys
import urllib.request
import zipfile
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
FOLDER_ID = "1r_PJlXlB2Qe5IDyLUilKSUf_ya535NhT"
HOME = Path.home() / ".config" / "nam96"
CONFIG = HOME / "rclone.conf"
REMOTE = "nam_drive"
PATTERN = "input_*"
DOWNLOADS = "https://downloads.rclone.org"


def _fetch(url: str) -> bytes:
    request = urllib.request.Request(url, headers={"User-Agent": "Mozilla/5.0"})
    with urllib.request.urlopen(request, timeout=120) as response:
        return response.read()


def find_rclone() -> str:
    """The installed rclone, or one downloaded to ~/.config/nam96/."""
    installed = shutil.which("rclone")
    if installed:
        return installed
    exe = "rclone.exe" if os.name == "nt" else "rclone"
    local = HOME / exe
    if local.exists():
        return str(local)
    system = {"Linux": "linux", "Darwin": "osx", "Windows": "windows"}[
        platform.system()
    ]
    arm = platform.machine().lower() in ("arm64", "aarch64")
    version = _fetch(f"{DOWNLOADS}/version.txt").decode().split()[-1]
    name = f"rclone-{version}-{system}-{'arm64' if arm else 'amd64'}.zip"
    print(f"Downloading {name}...", flush=True)
    data = _fetch(f"{DOWNLOADS}/{version}/{name}")
    sums = _fetch(f"{DOWNLOADS}/{version}/SHA256SUMS").decode().splitlines()
    expected = [line.split()[0] for line in sums if line.endswith(f"  {name}")]
    if expected != [hashlib.sha256(data).hexdigest()]:
        raise SystemExit(f"{name}: checksum mismatch; nothing was installed")
    with zipfile.ZipFile(io.BytesIO(data)) as archive:
        member = next(n for n in archive.namelist() if n.endswith(f"/{exe}"))
        local.write_bytes(archive.read(member))
    local.chmod(0o755)
    return str(local)


def rclone(exe: str, *args: str, **kwargs) -> subprocess.CompletedProcess:
    return subprocess.run([exe, "--config", str(CONFIG), *args], **kwargs)


def sign_in(exe: str):
    test = rclone(exe, "lsf", f"{REMOTE}:", capture_output=True)
    if test.returncode == 0:
        return
    print(
        "Sign in to Google in the browser window. If none opens, open the "
        "http://127.0.0.1:53682/... link printed below on this machine.",
        flush=True,
    )
    result = rclone(
        exe, "config", "create", REMOTE, "drive",
        "scope=drive", f"root_folder_id={FOLDER_ID}",
        stdout=subprocess.DEVNULL,  # It would print the access token
    )  # fmt: skip
    if result.returncode != 0:
        raise SystemExit("Sign-in failed; run the script again to retry")
    if rclone(exe, "lsf", f"{REMOTE}:", stdout=subprocess.DEVNULL).returncode != 0:
        raise SystemExit("Signed in, but the Drive folder can't be opened (see above)")


def upload(exe: str, source: Path, destination: str) -> bool:
    copy = rclone(
        exe, "copy", str(source), destination,
        "--include", PATTERN, "--max-depth", "1", "--checksum",
        "--drive-chunk-size", "64M", "--progress",
    )  # fmt: skip
    if copy.returncode != 0:
        return False
    print("\nComparing checksums...", flush=True)
    check = rclone(
        exe, "check", str(source), destination,
        "--include", PATTERN, "--max-depth", "1", "--one-way",
    )  # fmt: skip
    return check.returncode == 0


def main():
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument("--source", type=Path, default=REPO / "capture_files")
    args = parser.parse_args()
    files = sorted(p for p in args.source.glob(PATTERN) if p.is_file())
    if not files:
        raise SystemExit(f"No {PATTERN} files in {args.source}")
    size = sum(p.stat().st_size for p in files)
    print(f"{len(files)} files, {size / 1e9:.2f} GB, from {args.source}", flush=True)
    HOME.mkdir(parents=True, exist_ok=True, mode=0o700)
    exe = find_rclone()
    sign_in(exe)
    if not upload(exe, args.source, f"{REMOTE}:"):
        raise SystemExit("Not everything was uploaded; run the script again")
    print(f"Done: https://drive.google.com/drive/folders/{FOLDER_ID}")


if __name__ == "__main__":
    sys.exit(main())
