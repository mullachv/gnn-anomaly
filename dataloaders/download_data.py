"""
Download CIDDS-001 dataset if not already downloaded.
"""
import os
from io import BytesIO
from pathlib import Path
from urllib.request import urlopen
from zipfile import ZipFile


DATA_DIR = Path(__file__).parent.parent / "data"
DOWNLOAD_INDICATOR = DATA_DIR / ".download_complete"
URL = "https://www.hs-coburg.de/wp-content/uploads/2024/11/CIDDS-001.zip"


def is_downloaded():
    """Check if data has already been downloaded."""
    return DOWNLOAD_INDICATOR.exists()


def download_data(force=False):
    """
    Download CIDDS-001 dataset if not already downloaded.
    
    Args:
        force: If True, download even if already downloaded
        
    Returns:
        True if download was performed, False if skipped
    """
    if is_downloaded() and not force:
        print(f"Data already downloaded (indicator: {DOWNLOAD_INDICATOR})")
        print(f"Use force=True to re-download")
        return False
    
    # Create data directory if needed
    DATA_DIR.mkdir(parents=True, exist_ok=True)
    
    print(f"Downloading CIDDS-001 dataset from {URL}...")
    print("This may take several minutes...")
    
    with urlopen(URL) as zurl:
        with ZipFile(BytesIO(zurl.read())) as zfile:
            zfile.extractall(DATA_DIR)
    
    # Create indicator file
    DOWNLOAD_INDICATOR.touch()
    
    print(f"Download complete. Data extracted to {DATA_DIR}")
    return True


if __name__ == "__main__":
    download_data()
