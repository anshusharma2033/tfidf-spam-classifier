"""Download and extract the UCI SMS Spam Collection dataset."""
from pathlib import Path
from urllib.request import urlopen
from zipfile import ZipFile
from io import BytesIO

DATA_DIR = Path("data")
DATA_FILE = DATA_DIR / "SMSSpamCollection"
DATASET_URL = "https://archive.ics.uci.edu/static/public/228/sms+spam+collection.zip"


def main() -> None:
    DATA_DIR.mkdir(parents=True, exist_ok=True)

    if DATA_FILE.exists():
        print(f"Dataset already exists: {DATA_FILE}")
        return

    print("Downloading the UCI SMS Spam Collection dataset...")
    with urlopen(DATASET_URL, timeout=60) as response:
        archive_bytes = response.read()

    with ZipFile(BytesIO(archive_bytes)) as archive:
        member = next(
            (name for name in archive.namelist() if name.endswith("SMSSpamCollection")),
            None,
        )
        if member is None:
            raise RuntimeError("SMSSpamCollection file was not found in the downloaded archive.")
        DATA_FILE.write_bytes(archive.read(member))

    print(f"Dataset saved to {DATA_FILE}")


if __name__ == "__main__":
    main()
