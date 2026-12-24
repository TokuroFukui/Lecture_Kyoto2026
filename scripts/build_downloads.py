"""Build the student downloads for GitHub Pages from the public notebooks."""

from pathlib import Path
from shutil import copyfile
from zipfile import ZIP_DEFLATED, ZipFile, ZipInfo


ROOT = Path(__file__).resolve().parents[1]
SOURCE = ROOT / "src" / "notebooks"
DOWNLOADS = ROOT / "docs" / "assets" / "downloads"


def build_zip(lecture, notebook, files):
    """Keep paths relative to the notebook, with reproducible timestamps."""
    folder = SOURCE / lecture
    with ZipFile(DOWNLOADS / f"{notebook}.zip", "w") as archive:
        for name in (f"{notebook}.ipynb", *files):
            data = (folder / name).read_bytes()
            archive.writestr(ZipInfo(name), data, compress_type=ZIP_DEFLATED)


def main():
    DOWNLOADS.mkdir(parents=True, exist_ok=True)
    for path in (SOURCE / "1/gem_yukawa_public.ipynb", SOURCE / "2/gem_tensor_public.ipynb"):
        copyfile(path, DOWNLOADS / path.name)

    # Include only the files needed for the third exercise.
    build_zip("3", "gem_obep_public", (
        "g3rs.py",
        "gem_nt.py",
        "gem_tools.py",
        "obep.py",
        "physconst.py",
    ))

    # Colab and local Jupyter use the same modules and np phase shifts.
    folder = SOURCE / "4"
    files = sorted(folder.glob("src/*.py")) + sorted(folder.glob("PWA93/*_np.txt"))
    build_zip("4", "ls_pionless_public", [p.relative_to(folder).as_posix() for p in files])

    # The three-body GEM exercise reads the channel list and fitted two-body LECs.
    build_zip("5", "gem3b_pionless_public", (
        "src/basis.py",
        "src/coordinate.py",
        "src/folding.py",
        "src/potential.py",
        "src/projection.py",
        "src/threebody.py",
        "src/triton.py",
        "data/channels.dat",
        "data/lecs_PWA93_NLO.json",
    ))

    # The OBEP + Fujita–Miyazawa exercise uses the channel list and no LEC file.
    build_zip("6", "gem3b_OBEP+FM_public", (
        "src/basis.py",
        "src/coordinate.py",
        "src/fm_angular.py",
        "src/fm_coupling.py",
        "src/fm_threebody.py",
        "src/folding.py",
        "src/obep_kernel.py",
        "src/obep_momentum.py",
        "src/potential.py",
        "src/projection.py",
        "src/threebody.py",
        "src/triton.py",
        "data/channels.dat",
    ))


if __name__ == "__main__":
    main()
