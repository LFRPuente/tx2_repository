"""Install the pinned, checksum-verified MediaMTX Windows relay locally."""

import hashlib
import io
import zipfile
from pathlib import Path
from urllib.request import urlopen

VERSION = "v1.21.4"
ARCHIVE_SHA256 = "835645b2700ffce4d2b6cb04bfa0aadce95335da6dfc0d7c2114e6da585734f8"
URL = f"https://github.com/bluenviron/mediamtx/releases/download/{VERSION}/mediamtx_{VERSION}_windows_amd64.zip"


def install() -> Path:
    with urlopen(URL, timeout=60) as response:
        archive = response.read()
    if hashlib.sha256(archive).hexdigest() != ARCHIVE_SHA256:
        raise RuntimeError("MediaMTX archive checksum did not match the pinned release")
    destination = Path(__file__).resolve().parents[1] / "outputs" / "media_gateway"
    destination.mkdir(parents=True, exist_ok=True)
    with zipfile.ZipFile(io.BytesIO(archive)) as bundle:
        for name in ("mediamtx.exe", "LICENSE"):
            if name in bundle.namelist():
                (destination / name).write_bytes(bundle.read(name))
    return destination / "mediamtx.exe"


if __name__ == "__main__":
    print(install())
