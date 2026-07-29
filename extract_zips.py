import zipfile
from pathlib import Path

def extract_corr_unw(base):
    base_dir = Path(base)
    zip_dir = base_dir / "zip_files"

    unw_dir = base_dir / "unwrapped_phase"
    corr_dir = base_dir / "correlation"

    unw_dir.mkdir(exist_ok=True)
    corr_dir.mkdir(exist_ok=True)

    zip_files = sorted(zip_dir.glob("*.zip"))

    for zip_path in zip_files:

        print(f"extracting {zip_path.name}")

        try:

            with zipfile.ZipFile(zip_path) as z:

                for member in z.namelist():

                    lower = member.lower()

                    if lower.endswith(".tif"):

                        if "unw_phase" in lower:

                            filename = Path(member).name

                            with z.open(member) as src:
                                with open(unw_dir / filename, "wb") as dst:
                                    dst.write(src.read())

                        elif "_corr" in lower:

                            filename = Path(member).name

                            with z.open(member) as src:
                                with open(corr_dir / filename, "wb") as dst:
                                    dst.write(src.read())


        except Exception as e:
            print(f"Could not extract {zip_path.name}")
            print(e)

    print("Finished Extraction!")
if __name__ == "__main__":
    extract_corr_unw("inSAR_negative_files")
