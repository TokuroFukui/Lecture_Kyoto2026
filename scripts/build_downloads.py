"""Build the student downloads for GitHub Pages from the public notebooks."""

from pathlib import Path
from shutil import copyfile
from zipfile import ZIP_DEFLATED, ZipFile, ZipInfo


ROOT = Path(__file__).resolve().parents[1]
SOURCE = ROOT / "src" / "notebooks"
DOWNLOADS = ROOT / "docs" / "assets" / "downloads"


def main():
    DOWNLOADS.mkdir(parents=True, exist_ok=True)
    for path in (SOURCE / "1/gem_yukawa_public.ipynb", SOURCE / "2/gem_tensor_public.ipynb"):
        copyfile(path, DOWNLOADS / path.name)

    # Include only the files needed for the third exercise.
    files = (
        "gem_obep_public.ipynb",
        "g3rs.py",
        "gem_nt.py",
        "gem_tools.py",
        "obep.py",
        "physconst.py",
    )
    with ZipFile(DOWNLOADS / "gem_obep_public.zip", "w") as archive:
        for name in files:
            # Use a fixed timestamp so unchanged files give the same archive.
            data = (SOURCE / "3" / name).read_bytes()
            archive.writestr(ZipInfo(name), data, compress_type=ZIP_DEFLATED)


if __name__ == "__main__":
    main()
