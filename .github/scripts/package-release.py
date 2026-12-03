"""Create and smoke-test a Linux tarball or Windows ZIP."""

import argparse
import hashlib
import json
import shutil
import subprocess
import tempfile
from pathlib import Path


AUDIO_FILES = (
    "cachoeira_loop.opus", "agua_corrente.opus", "vento.opus",
    "vegetacao_grama.opus", "vegetacao_folhas.opus", "passaros.opus",
)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("platform", choices=("linux-x64", "windows-x64"))
    parser.add_argument("binary", type=Path)
    args = parser.parse_args()

    repo = Path(__file__).resolve().parents[2]
    dist = repo / "dist"
    dist.mkdir(exist_ok=True)
    package_name = f"cachoeira-{args.platform}"
    archive_format = "zip" if args.platform == "windows-x64" else "gztar"

    with tempfile.TemporaryDirectory(prefix="cachoeira-") as workspace:
        package = Path(workspace) / package_name
        package.mkdir()
        executable = package / args.binary.name
        shutil.copy2(args.binary, executable)
        (package / "assets").mkdir()
        for name in AUDIO_FILES:
            shutil.copy2(repo / "cachoeira" / "assets" / name, package / "assets" / name)
        shutil.copy2(repo / "docs" / "running-a-release.md", package / "README.md")

        archive = Path(shutil.make_archive(str(dist / package_name), archive_format, workspace, package_name))

    with tempfile.TemporaryDirectory(prefix="cachoeira-smoke-") as extracted:
        shutil.unpack_archive(archive, extracted)
        installed = Path(extracted) / package_name
        settings = json.loads(subprocess.check_output(
            [str(installed / args.binary.name), "--list-settings"], cwd=extracted, timeout=30,
        ))
        if "waterfall" not in settings:
            raise RuntimeError("The packaged executable did not print the expected settings")
        if not all((installed / "assets" / name).is_file() for name in AUDIO_FILES):
            raise RuntimeError("The archive is missing its audio files")

    with archive.open("rb") as stream:
        digest = hashlib.file_digest(stream, "sha256").hexdigest()
    archive.with_name(archive.name + ".sha256").write_text(
        f"{digest}  {archive.name}\n", encoding="ascii", newline="\n"
    )
    print(archive)


if __name__ == "__main__":
    main()
