"""Download the public data and verify the committed benchmark hashes."""

import hashlib
from pathlib import Path
from urllib.request import Request, urlopen

ROOT = Path(__file__).resolve().parents[1]


def main():
    folder = ROOT / "data"
    folder.mkdir(exist_ok=True)
    manifest = (ROOT / "data_manifest.txt").read_text(encoding="utf-8")
    for entry in manifest.splitlines():
        expected, name, url = entry.split(maxsplit=2)
        target = folder / name
        if target.exists():
            with target.open("rb") as stream:
                actual = hashlib.file_digest(stream, "sha256").hexdigest()
            if actual != expected:
                raise SystemExit(f"Checksum mismatch for {target}. Move it aside before retrying.")
        else:
            request = Request(url, headers={"User-Agent": "Python graph benchmark downloader"})
            with urlopen(request, timeout=90) as response:
                data = response.read()
            if hashlib.sha256(data).hexdigest() != expected:
                raise SystemExit(f"Checksum mismatch for the download of {name} from {url}.")
            temporary = target.with_suffix(".npz.part")
            temporary.write_bytes(data)
            temporary.replace(target)
        print(f"Verified {name}", flush=True)


if __name__ == "__main__":
    main()
