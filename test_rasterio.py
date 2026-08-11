import rasterio
from pathlib import Path
base_dir = Path("inSAR_value_files")
unw_dir = base_dir / "correlation"

with rasterio.open(unw_dir / "S1_000201_IW1_20260611_20260629_VV_INT80_AFF6_corr.tif") as src:
    print("CRS:", src.crs)
    print("NoData:", src.nodata)
    print("Dtype:", src.dtypes)
    print("Width:", src.width)
    print("Height:", src.height)
    print("Mask flags:", src.mask_flag_enums)
