import requests
from pathlib import Path

#Making the folder structure
base_dir = Path("inSAR_value_files")

zip_dir = base_dir / "zip_files"

base_dir.mkdir(exist_ok=True)
zip_dir.mkdir(exist_ok=True)

with open("asf_download_urls.txt") as f:
    urls = [line.strip() for line in f if line.strip()]

for i, url in enumerate(urls, start=1):

    file_name = zip_dir / f"product_{i:04d}.zip"

    if file_name.exists():
        print(f"Skipping existing file: {file_name.name}")
        continue

    print(f"Downloading {i} / {len(urls)}")

    response = requests.get(url, stream=True)
    response.raise_for_status()

    with open(file_name, "wb") as out:
        for chunk in response.iter_content(1024 * 1024):
            out.write(chunk)

print("All downloads complete.")
