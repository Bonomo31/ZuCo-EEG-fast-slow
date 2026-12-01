#!/usr/bin/env python3
"""Download selected EEG cohorts used by GENet."""

import argparse
import hashlib
import json
from pathlib import Path
import shutil
import subprocess
from zipfile import BadZipFile, ZipFile, is_zipfile


ROOT = Path(__file__).resolve().parent
DEFAULT_DATA = ROOT / "data" / "genet_other"
DEFAULT_DATASETS = ("adhd", "mci", "parkinson")
REPOD = "https://repod.icm.edu.pl"
SOURCES = {
    "adhd": "https://api.kaggle.com/v1/datasets/download/abinayajone/adhd-eeg-dataset?datasetVersionNumber=1",
    "mci": (
        "https://drive.usercontent.google.com/download?"
        "id=1hG5v_COjPNzejRaL9XJAFERee9i2_V04&export=download&confirm=t"
    ),
    "parkinson": "https://www.dropbox.com/s/neaxtum8zb9xmnc/Data%20and%20Code.zip?dl=1",
    "schizophrenia": f"{REPOD}/api/datasets/:persistentId/versions/1.0?persistentId=doi:10.18150/repod.0107441",
}
SZ2_GROUPS = {f"{prefix}{number:02d}.edf": label
              for prefix, label in (("h", "control"), ("s", "schizophrenia"))
              for number in range(1, 15)}
# ADHD: https://doi.org/10.21227/rzfh-zn36 (mirrors of the MATLAB release).
# MCI: https://misp.mui.ac.ir/fa/eeg-data (original 27-person release).
# Parkinson: https://narayanan.lab.uiowa.edu/datasets (Iowa raw data only).
IOWA = "Dataset/IowaDataset/Raw data/"
ADHD_GROUPS = {"ADHD_part1": "adhd", "ADHD_part2": "adhd",
               "Control_part1": "control", "Control_part2": "control"}
ADHD_MIRROR = (
    "https://raw.githubusercontent.com/Prateekrajput9/"
    "Multineurodevelopment-disorder-detection/4b704d1b982ec49719abe7371793b3a5eac789ec/adhd/"
)


def download_zip(url, path):
    if is_zipfile(path):
        return path
    partial = path.with_suffix(".zip.part")
    subprocess.run([
        "curl", "--fail", "--show-error", "--location", "--retry", "3",
        "--connect-timeout", "20", "--output", str(partial), url,
    ], check=True)
    if not is_zipfile(partial):
        raise ValueError(f"Il download {path.name} non è uno ZIP valido.")
    partial.replace(path)
    return path


def copy_member(archive, member, target):
    if target.is_file() and target.stat().st_size == member.file_size:
        return
    target.parent.mkdir(parents=True, exist_ok=True)
    partial = target.with_name(target.name + ".part")
    try:
        with archive.open(member) as source, partial.open("wb") as output:
            shutil.copyfileobj(source, output)
        partial.replace(target)
    finally:
        partial.unlink(missing_ok=True)


def extract_adhd(archive, dest, part=None):
    for member in archive.infolist():
        name = Path(member.filename)
        if not name.parts or name.parts[0] == "__MACOSX" or name.name.startswith("._"):
            continue
        group = part or name.parts[0]
        if name.suffix.lower() == ".mat" and group in ADHD_GROUPS:
            label = ADHD_GROUPS[group]
            copy_member(archive, member, dest / label / f"{group}_{name.name}")
        elif name.name in {"Channel_Labels.docx", "Standard-10-20-Cap19new.ced"}:
            copy_member(archive, member, dest / name.name)


def download_adhd(dest):
    if is_zipfile(dest / "adhd.zip"):
        with ZipFile(dest / "adhd.zip") as archive:
            extract_adhd(archive, dest)
    else:
        try:
            for part in (*ADHD_GROUPS, "Channel_Labels", "Standard-10-20-Cap19new"):
                filename = f"{part}.zip"
                print(f"ADHD: {filename} (mirror GitHub)", flush=True)
                with ZipFile(download_zip(ADHD_MIRROR + filename, dest / filename)) as archive:
                    extract_adhd(archive, dest, part)
        except (OSError, ValueError, BadZipFile, subprocess.CalledProcessError) as exc:
            print(f"Mirror GitHub: {exc}. Provo l'API Kaggle.", flush=True)
            with ZipFile(download_zip(SOURCES["adhd"], dest / "adhd.zip")) as archive:
                extract_adhd(archive, dest)
    counts = {label: len(list((dest / label).glob("*.mat"))) for label in ("adhd", "control")}
    if counts != {"adhd": 61, "control": 60} or not (dest / "Channel_Labels.docx").is_file():
        raise ValueError(f"Archivio ADHD inatteso: {counts}.")


def extract_mci(archive, dest):
    names = {Path(member.filename).name: member for member in archive.infolist()}
    expected = [f"{i}.edf" for i in range(1, 28)] + ["states.xlsx"]
    if not set(expected).issubset(names):
        raise ValueError("Servono i 27 EDF originali e states.xlsx.")
    for name in expected:
        copy_member(archive, names[name], dest / name)


def extract_parkinson(dest):
    from remotezip import RemoteZip

    with RemoteZip(SOURCES["parkinson"], initial_buffer_size=524288, timeout=120) as archive:
        members = {
            Path(item.filename).name: item for item in archive.infolist()
            if item.filename.startswith(IOWA) and Path(item.filename).suffix in {".vhdr", ".vmrk", ".eeg"}
        }
        headers = sorted(Path(name) for name in members if name.endswith(".vhdr"))
        counts = (sum(path.stem.startswith("PD") for path in headers),
                  sum(path.stem.startswith("Control") for path in headers))
        if counts != (14, 14) or len(headers) != 28:
            raise ValueError(f"Coorte BrainVision Iowa inattesa: {counts}.")
        for header in headers:
            for suffix in (".vhdr", ".vmrk", ".eeg"):
                name = header.with_suffix(suffix).name
                copy_member(archive, members[name], dest / name)
            print(f"Iowa: {header.stem}", flush=True)


def download_sz2(dest):
    payload = subprocess.check_output(
        ["curl", "-fsSL", "--retry", "3", "--max-time", "60", SOURCES["schizophrenia"]]
    )
    release = json.loads(payload)
    files = {row["dataFile"]["filename"].lower(): row["dataFile"] for row in release["data"]["files"]}
    if release["status"] != "OK" or files.keys() != SZ2_GROUPS.keys():
        raise ValueError("RepOD SZ2: attesi i 28 EDF originali h01–h14 e s01–s14.")

    def matches(path, record):
        checksum = record["checksum"]
        if checksum["type"] != "MD5":
            raise ValueError("RepOD SZ2: formato del checksum cambiato.")
        if not path.is_file() or path.stat().st_size != record["filesize"]:
            return False
        with path.open("rb") as stream:
            return hashlib.file_digest(stream, "md5").hexdigest() == checksum["value"].lower()

    for name, record in sorted(files.items()):
        target = dest / name
        if matches(target, record):
            continue
        partial = target.with_suffix(".edf.part")
        try:
            subprocess.run(
                ["curl", "-fsSL", "--retry", "3", "--connect-timeout", "20", "--max-time", "180",
                 "--output", str(partial), f"{REPOD}/api/access/datafile/{int(record['id'])}"],
                check=True,
            )
            if not matches(partial, record):
                raise ValueError(f"{name}: dimensione o checksum diverso da RepOD.")
            partial.replace(target)
            print(f"SZ2: {name} verificato", flush=True)
        finally:
            partial.unlink(missing_ok=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--datasets", nargs="+", choices=tuple(SOURCES), default=DEFAULT_DATASETS)
    parser.add_argument("--output", type=Path, default=DEFAULT_DATA)
    args = parser.parse_args()
    failed = []
    for dataset in dict.fromkeys(args.datasets):
        dest = args.output / dataset
        dest.mkdir(parents=True, exist_ok=True)
        try:
            if dataset == "parkinson":
                extract_parkinson(dest)
            elif dataset == "schizophrenia":
                download_sz2(dest)
            elif dataset == "adhd":
                download_adhd(dest)
            else:
                with ZipFile(download_zip(SOURCES[dataset], dest / f"{dataset}.zip")) as archive:
                    extract_mci(archive, dest)
            print(f"{dataset}: dati pronti in {dest.resolve()}", flush=True)
        except (OSError, ValueError, KeyError, ImportError, RuntimeError,
                BadZipFile, subprocess.CalledProcessError) as exc:
            failed.append(dataset)
            print(f"{dataset}: download interrotto, {exc}", flush=True)
    if failed:
        parser.exit(1, "Download da riprendere: " + ", ".join(failed) + "\n")


if __name__ == "__main__":
    main()
