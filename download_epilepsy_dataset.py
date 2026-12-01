#!/usr/bin/env python3
"""Download the 14 MATLAB recordings cited by GENet and write participants.csv."""

import argparse
from concurrent.futures import ThreadPoolExecutor
import csv
from pathlib import Path
import subprocess
from tempfile import NamedTemporaryFile


DEFAULT_DATA = Path(__file__).resolve().parent / "data" / "epilepsy_genet"
DRIVE = "https://drive.usercontent.google.com/download"
# https://drive.google.com/drive/folders/1rvvPzAIKT9jmNCpXnRKTn9B2qZIrwiBw
RECORDINGS = {
    "001": "19zxWXoK1Y36CiQq3HgIYFSeyQN7mZtc5",
    "002": "1O3ppx3qtO_-j4pwm6VVOoLkK8PToLwiQ",
    "003": "1XtjlxhNjclCxmiVCYjNfPgnkt_HLdgzn",
    "004": "1cOsa645O2q-YRlrKxlTIP93GhNlkO7W0",
    "005": "1srHo5g1XQrE7hbf9tlslB61eWaYov3o8",
    "007": "17XDPy9aSlpIYzC51zSRm3cV_oPtXMgA7",
    "008": "1-CYLuKX7L4o_EZmVxPAna_bj9Dc5Ju_g",
    "009": "1iVq45L4dDJ45SFR8_1OgEPG0B6uaY507",
    "010": "1eSdh967Fc7imVNKZXHcHAjbbG71MiktE",
    "011": "1A9yz6-uTTMOc1zlxzZYRipmkrZsUCN5Y",
    "012": "1XPjU5m_mBN2PXrLzE8chGiH9xot2b7Ex",
    "014": "15okePwvKoncGEVUVKpM9R60pnuzK9Rxo",
    "016": "1zc3OlLbCj_yXY3kJ6SGY6ylsm22w_9h4",
    "017": "1IZojj37RSDHwIgUJA5FmtyTeQFOOnFN2",
}
# The authors list the seven epilepsy codes in participants_codes.docx.
EPILEPSY = frozenset({"001", "002", "003", "005", "010", "014", "016"})
CODEBOOK_ID = "1yz7Kv-E7R_DBFAWDMyDBfrXdkxYjTqBk"


def has_header(path, header):
    if not path.is_file():
        return False
    with path.open("rb") as stream:
        return stream.read(len(header)) == header


def download(file_id, path, header):
    if has_header(path, header):
        print(f"Già presente: {path.name}", flush=True)
        return
    with NamedTemporaryFile(dir=path.parent, prefix=f".{path.name}.", delete=False) as stream:
        temporary = Path(stream.name)
    try:
        url = f"{DRIVE}?id={file_id}&export=download&confirm=t"
        subprocess.run([
            "curl", "--fail", "--silent", "--show-error", "--location",
            "--retry", "3", "--connect-timeout", "20", "--max-time", "300",
            "--output", str(temporary), url,
        ], check=True)
        if not has_header(temporary, header):
            raise ValueError(f"Formato inatteso per {path.name}. Controllare il link Drive.")
        temporary.replace(path)
        print(f"Scaricato: {path.name}", flush=True)
    finally:
        temporary.unlink(missing_ok=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=DEFAULT_DATA)
    parser.add_argument("--jobs", type=int, default=3)
    args = parser.parse_args()
    if args.jobs < 1:
        parser.error("--jobs deve essere positivo.")
    args.output.mkdir(parents=True, exist_ok=True)
    with ThreadPoolExecutor(max_workers=args.jobs) as executor:
        jobs = [
            executor.submit(download, file_id, args.output / f"subj{subject}.mat", b"MATLAB 5.0 MAT-file")
            for subject, file_id in RECORDINGS.items()
        ]
        jobs.append(executor.submit(
            download, CODEBOOK_ID, args.output / "participants_codes.docx", b"PK\x03\x04"
        ))
        for job in jobs:
            job.result()

    with NamedTemporaryFile(mode="w", newline="", encoding="utf-8", dir=args.output, delete=False) as stream:
        temporary = Path(stream.name)
        writer = csv.writer(stream)
        writer.writerow(["participant_id", "clinical_label", "mat_file"])
        for subject in RECORDINGS:
            label = "epilepsy" if subject in EPILEPSY else "control"
            writer.writerow([subject, label, f"subj{subject}.mat"])
    temporary.replace(args.output / "participants.csv")
    print(f"Dataset: {args.output.resolve()} (7 epilessia, 7 controlli)")


if __name__ == "__main__":
    main()
