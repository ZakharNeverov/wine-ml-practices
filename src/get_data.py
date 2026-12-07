from hashlib import sha256
from io import BytesIO
from pathlib import Path
from tempfile import NamedTemporaryFile
from urllib.request import urlopen
from zipfile import ZipFile

from src.timing import TimeLogger

URL = "https://archive.ics.uci.edu/static/public/109/wine.zip"
DIGEST = "6be6b1203f3d51df0b553a70e57b8a723cd405683958204f96d23d7cd6aea659"
RAW = Path("data/raw/wine.data")


def main() -> None:
    with TimeLogger("get_data"):
        with TimeLogger("download"), urlopen(URL, timeout=30) as response:
            with ZipFile(BytesIO(response.read())) as archive:
                data = archive.read("wine.data")
        if sha256(data).hexdigest() != DIGEST:
            raise ValueError("Invalid wine.data checksum")
        RAW.parent.mkdir(parents=True, exist_ok=True)
        with NamedTemporaryFile(dir=RAW.parent, delete=False) as output:
            output.write(data)
        Path(output.name).replace(RAW)
        print(f"{RAW}: {len(data.splitlines())} rows")


if __name__ == "__main__":
    main()
