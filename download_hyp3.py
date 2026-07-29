import requests
from pathlib import Path

def download(base_name, url_file):
    #Making the folder structure
    base_dir = Path(base_name)

    zip_dir = base_dir / "zip_files"

    base_dir.mkdir(exist_ok=True)
    zip_dir.mkdir(exist_ok=True)

    with open(url_file) as f:
        urls = [line.strip() for line in f if line.strip()]

    for i, url in enumerate(urls, start=1):

        file_name = zip_dir / f"product_{i:04d}.zip"

        if file_name.exists():
            print(f"Skipping existing file: {file_name.name}")
            continue

        print(f"Downloading {i} / {len(urls)}")

        response = requests.get(url, stream=True, timeout=60)
        response.raise_for_status()

        with open(file_name, "wb") as out:
            for chunk in response.iter_content(1024 * 1024):
                out.write(chunk)

    print("All downloads complete.")

if __name__ == "__main__":
    download("inSAR_negative_files", "negative_download_urls_v1.txt")
