import rasterio
from pathlib import Path
base_dir = Path("inSAR_value_files")
unw_dir = base_dir / "unwrapped_phase"

with rasterio.open(unw_dir / "S1_000201_IW1_20260611_20260629_VV_INT80_AFF6_unw_phase.tif") as src:
    print(src.crs)
    print(src.res)
    print(src.width, src.height)
