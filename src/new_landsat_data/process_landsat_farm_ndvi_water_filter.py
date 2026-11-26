import ee
import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F
from pathlib import Path

# ------------------------------------------------------------------
# Negative-sample land-cover filtering (cropland confound mitigation)
# ------------------------------------------------------------------
# The dataset-analysis pass found that the clay-mineral ratio channel
# separates VALUE from NEGATIVE more strongly than any other feature --
# but in the geologically "wrong" direction (NEGATIVE higher), and it
# lines up with visibly farmland-like rectangular field patterns in a
# chunk of the negative samples. Cultivated/tilled soil has its own
# strong, non-geological spectral signature that can swamp or invert
# a genuine hydrothermal-alteration signal.
#
# This filter screens negative candidate points by cropland fraction
# BEFORE the (expensive) Landsat scene fetch, using a tiered rule
# rather than a hard cutoff, since some farmland-adjacent negatives are
# fine and a hard reject would just trade one confound for another
# ("negatives are never farmland" is its own artificial signal):
#
#   fraction <  CROPLAND_LOW_THRESHOLD   -> always accept
#   fraction >  CROPLAND_HIGH_THRESHOLD  -> always reject
#   otherwise ("moderate")               -> accept, but capped so at
#                                            most CROPLAND_MID_BAND_TARGET
#                                            of ACCEPTED negatives fall
#                                            in this moderate band
#
# This filter is OFF by default (apply_cropland_filter=False in
# getLandsat) so the VALUE dataset call is completely unaffected unless
# you explicitly opt in for the NEGATIVE call.
WORLDCOVER_CROPLAND_CLASS = 40  # ESA WorldCover v200 "Cropland" class code

CROPLAND_LOW_THRESHOLD = 0.30    # below: always accept
CROPLAND_HIGH_THRESHOLD = 0.70   # above: always reject
CROPLAND_MID_BAND_TARGET = 0.15  # cap on share of ACCEPTED negatives
                                  # allowed to sit in the moderate band

# ------------------------------------------------------------------
# NDVI / water filtering (negative samples only)
# ------------------------------------------------------------------
# NDVI is deliberately tiered rather than hard-cut at 0.30. A hard
# vegetation cutoff would create the artificial rule "negative =
# unvegetated", which is especially undesirable for a mineral-zone
# classifier because realistic negatives can be vegetated.
NDVI_LOW_THRESHOLD = 0.20     # below: always accept
NDVI_HIGH_THRESHOLD = 0.60    # above: always reject
NDVI_MID_BAND_TARGET = 0.25   # cap on share of ACCEPTED negatives in
                              # the moderate NDVI band

# NDWI water fraction. This is a conservative screen for water-
# dominated ROIs, while still allowing some water-adjacent negatives.
NDWI_LOW_THRESHOLD = 0.05     # below: always accept
NDWI_HIGH_THRESHOLD = 0.30    # above: always reject
NDWI_MID_BAND_TARGET = 0.10   # cap on share of ACCEPTED negatives in
                              # the moderate-water band

# A >0.01 reflectance floor prevents division by zero / near-zero
# denominators, but it does NOT cap the resulting ratio. For example,
# 0.8 / 0.0101 ~= 79.2. Such pixels can dominate normalization.
# Ratios above this cap are therefore treated as invalid pixels.
RATIO_MAX = 20.0


def get_ndvi_water_fraction(roi, date1=None, date2=None, scale=30):
    """Return mean NDVI and mean NDWI-derived water fraction for `roi`.

    NDVI = (B5 - B4) / (B5 + B4)
    NDWI = (B3 - B5) / (B3 + B5)

    The water fraction is the fraction of valid ROI pixels with
    NDWI > 0.30. The Landsat scene is selected separately later; this
    function uses a +/-30 day median Landsat composite to make the
    negative-point screening reasonably robust to a single scene.

    Returns:
        (mean_ndvi, water_fraction), both floats.
    """
    if date1 is None or date2 is None:
        raise ValueError("date1/date2 are required for NDVI/water filtering")

    buffer_date1 = ee.Date(date1).advance(-30, "day")
    buffer_date2 = ee.Date(date2).advance(30, "day")

    collection = (
        l8_sr
        .filterBounds(roi)
        .filterDate(buffer_date1, buffer_date2)
        .filter(ee.Filter.lt("CLOUD_COVER", 30))
    )

    # Apply the same basic QA exclusions used for the actual samples.
    def mask_scene(image):
        qa = image.select("QA_PIXEL")
        qa_radsat = image.select("QA_RADSAT")

        b3_not_saturated = qa_radsat.bitwiseAnd(1 << 2).eq(0)
        b4_not_saturated = qa_radsat.bitwiseAnd(1 << 3).eq(0)
        b5_not_saturated = qa_radsat.bitwiseAnd(1 << 4).eq(0)

        good = (
            qa.bitwiseAnd(1 << 0).eq(0)
            .And(qa.bitwiseAnd(1 << 1).eq(0))
            .And(qa.bitwiseAnd(1 << 2).eq(0))
            .And(qa.bitwiseAnd(1 << 3).eq(0))
            .And(qa.bitwiseAnd(1 << 4).eq(0))
            .And(qa.bitwiseAnd(1 << 5).eq(0))
            .And(b3_not_saturated)
            .And(b4_not_saturated)
            .And(b5_not_saturated)
        )

        b3 = image.select("SR_B3").multiply(0.0000275).add(-0.2)
        b4 = image.select("SR_B4").multiply(0.0000275).add(-0.2)
        b5 = image.select("SR_B5").multiply(0.0000275).add(-0.2)

        # Keep only pixels for which both indices are mathematically
        # meaningful. The reflectance floor is only used here to avoid
        # unstable denominators.
        ndvi_den = b5.add(b4)
        ndwi_den = b3.add(b5)
        valid = (
            good
            .And(ndvi_den.abs().gt(0.01))
            .And(ndwi_den.abs().gt(0.01))
        )

        ndvi = b5.subtract(b4).divide(ndvi_den).rename("ndvi")
        ndwi = b3.subtract(b5).divide(ndwi_den).rename("ndwi")
        return ee.Image.cat([ndvi, ndwi]).updateMask(valid)

    composite = collection.map(mask_scene).median()

    ndvi = composite.select("ndvi")
    ndwi = composite.select("ndwi")

    # Water is defined conservatively as NDWI > 0.30.
    water = ndwi.gt(0.30).rename("water")

    stats = ee.Image.cat([ndvi, water]).reduceRegion(
        reducer=ee.Reducer.mean(),
        geometry=roi,
        scale=scale,
        maxPixels=1e9,
    )

    info = stats.getInfo()
    mean_ndvi = info.get("ndvi")
    water_fraction = info.get("water")

    if mean_ndvi is None or water_fraction is None:
        raise RuntimeError("NDVI/water check returned no valid pixels")

    return float(mean_ndvi), float(water_fraction)


def classify_tier(fraction, low, high):
    """Classify a fraction into low / mid / high."""
    if fraction < low:
        return "low"
    elif fraction > high:
        return "high"
    else:
        return "mid"


def get_cropland_fraction(roi, date1=None, date2=None, source="worldcover", scale=10):
    """
    Fraction of pixels within `roi` that are cropland, in [0, 1].

    source="worldcover" (default, recommended):
        ESA/WorldCover/v200 -- a single static global 10m land-cover
        composite (2021 reference year). Class 40 = Cropland. Cheap
        (one static image, no date filtering) and robust. Field
        boundaries/cropland extent don't move much year to year, so
        the fixed reference year is a reasonable proxy even though it
        isn't matched to your Landsat scene's acquisition date.

    source="dynamic_world":
        GOOGLE/DYNAMIC WORLD/V1 -- near-real-time per-pixel class
        probabilities. Uses the continuous "crops" probability band,
        averaged over both space and the same +/-30 day date window
        used to search for a Landsat scene, so it's matched to the
        actual acquisition period. Slightly more expensive (an
        ImageCollection filter + composite) and occasionally has no
        coverage for a very narrow date/location window, in which case
        this function raises and the caller should fall back to
        "worldcover".

    Requires date1/date2 (the same date strings passed to
    getLandsat/findLandsat) when source="dynamic_world".
    """
    source = source.lower()

    if source == "worldcover":
        worldcover = ee.ImageCollection("ESA/WorldCover/v200").first()
        cropland_mask = worldcover.select("Map").eq(WORLDCOVER_CROPLAND_CLASS)

        stats = cropland_mask.reduceRegion(
            reducer=ee.Reducer.mean(),
            geometry=roi,
            scale=scale,
            maxPixels=1e9,
        )

        fraction = stats.get("Map")

    elif source == "dynamic_world":
        if date1 is None or date2 is None:
            raise ValueError("date1/date2 are required for source='dynamic_world'")

        buffer_date1 = ee.Date(date1).advance(-30, "day")
        buffer_date2 = ee.Date(date2).advance(30, "day")

        dw = (
            ee.ImageCollection("GOOGLE/DYNAMICWORLD/V1")
            .filterBounds(roi)
            .filterDate(buffer_date1, buffer_date2)
            .select("crops")
            .mean()
        )

        stats = dw.reduceRegion(
            reducer=ee.Reducer.mean(),
            geometry=roi,
            scale=scale,
            maxPixels=1e9,
        )

        fraction = stats.get("crops")

    else:
        raise ValueError(f"Unknown cropland source: {source!r}")

    fraction = ee.Number(fraction).getInfo()

    if fraction is None:
        raise RuntimeError(
            f"Cropland fraction came back empty (source={source}); "
            "likely no coverage for this ROI/date window."
        )

    return float(fraction)


def classify_cropland_tier(fraction, low=CROPLAND_LOW_THRESHOLD, high=CROPLAND_HIGH_THRESHOLD):
    """Bucket a cropland fraction into 'low' (always accept), 'high'
    (always reject), or 'mid' (accept subject to the running quota)."""
    if fraction < low:
        return "low"
    elif fraction > high:
        return "high"
    else:
        return "mid"


def fitToSize(size1, arr):
    tensor_v = torch.tensor(arr, dtype=torch.float32)

    #input shape is (C, H, W), need to be at least (1, C, H, W)
    tensor_v = F.interpolate(
        tensor_v.unsqueeze(0),
        size=(size1, size1),
        mode="bilinear",
        align_corners=False
    ).squeeze(0)

    return tensor_v.numpy()

def add_valid_fraction(roi, scale=30):
    def wrap(image):
        qa = image.select("QA_PIXEL")
        qa_radsat = image.select("QA_RADSAT")

        # QA_RADSAT saturation bits for Landsat 8:
        # B2 -> bit 1, B4 -> bit 3, B5 -> bit 4,
        # B6 -> bit 5, B7 -> bit 6.
        b2_not_saturated = qa_radsat.bitwiseAnd(1 << 1).eq(0)
        b4_not_saturated = qa_radsat.bitwiseAnd(1 << 3).eq(0)
        b5_not_saturated = qa_radsat.bitwiseAnd(1 << 4).eq(0)
        b6_not_saturated = qa_radsat.bitwiseAnd(1 << 5).eq(0)
        b7_not_saturated = qa_radsat.bitwiseAnd(1 << 6).eq(0)

        not_saturated = (
            b2_not_saturated
            .And(b4_not_saturated)
            .And(b5_not_saturated)
            .And(b6_not_saturated)
            .And(b7_not_saturated)
        )

        not_fill = qa.bitwiseAnd(1 << 0).eq(0)
        no_dilated_cloud = qa.bitwiseAnd(1 << 1).eq(0)
        no_cirrus = qa.bitwiseAnd(1 << 2).eq(0)
        no_cloud = qa.bitwiseAnd(1 << 3).eq(0)
        no_shadow = qa.bitwiseAnd(1 << 4).eq(0)
        no_snow = qa.bitwiseAnd(1 << 5).eq(0)

        good_mask = (
            not_fill
            .And(no_dilated_cloud)
            .And(no_cirrus)
            .And(no_cloud)
            .And(no_shadow)
            .And(no_snow)
            .And(not_saturated)
            .rename("valid")
        )

        stats = good_mask.reduceRegion(
            reducer=ee.Reducer.mean(),
            geometry=roi,
            scale=scale,
            maxPixels=1e9
        )

        return image.set("valid_fraction", stats.get("valid"))

    return wrap


def findLandsat(min_lon, min_lat, max_lon, max_lat, date1, date2, threshold):

    roi = ee.Geometry.Rectangle([min_lon, min_lat, max_lon, max_lat])

    buffer_date1 = ee.Date(date1).advance(-30, 'day')
    buffer_date2 = ee.Date(date2).advance(30, 'day')

    filtered_l8 = (
        l8_sr.filterBounds(roi)
        .filterDate(buffer_date1, buffer_date2)
        .filter(ee.Filter.lt("CLOUD_COVER", 15))
    )

    candidates = (
        filtered_l8
        .sort("CLOUD_COVER")
        .limit(10)
        .map(add_valid_fraction(roi))
    )

    good = candidates.filter(ee.Filter.gte('valid_fraction', threshold))

    if good.size().getInfo() == 0:
        return None

    # already sorted by cloud cover, so first() is the best qualifying scene
    selected = ee.Image(good.first())

    return selected.clipToBoundsAndScale(geometry=roi, scale=30)

def get_bbox(center_lon, center_lat, crop_size_km):
    half_span_km = crop_size_km / 2

    lat_buffer = half_span_km / 111.0
    lon_buffer = half_span_km / (111.0 * np.cos(np.radians(center_lat)))

    return (
        center_lon - lon_buffer,  # min_lon
        center_lat - lat_buffer,  # min_lat
        center_lon + lon_buffer,  # max_lon
        center_lat + lat_buffer,  # max_lat
    )

def getLandsat(
    points, parent_folder, successcsv_name, failedcsv_name, date1, date2,
    crop_size=4000, threshold=0.8,
    apply_cropland_filter=False,
    cropland_source="worldcover",
    cropland_low=CROPLAND_LOW_THRESHOLD,
    cropland_high=CROPLAND_HIGH_THRESHOLD,
    cropland_mid_target=CROPLAND_MID_BAND_TARGET,
    cropland_scale=10,
    apply_ndvi_filter=False,
    ndvi_low=NDVI_LOW_THRESHOLD,
    ndvi_high=NDVI_HIGH_THRESHOLD,
    ndvi_mid_target=NDVI_MID_BAND_TARGET,
    apply_water_filter=False,
    water_low=NDWI_LOW_THRESHOLD,
    water_high=NDWI_HIGH_THRESHOLD,
    water_mid_target=NDWI_MID_BAND_TARGET,
    ratio_max=RATIO_MAX,
):
    """
    apply_cropland_filter: leave False (default) for the VALUE dataset.
        Set True only for the NEGATIVE dataset call to screen out
        farmland-dominated points using the tiered rule described above
        get_cropland_fraction().

    NOTE on the moderate-cropland quota: it's tracked with simple
    in-memory counters across THIS call's `points` list, in order. That
    means it's order-dependent -- if `points` is grouped by lithology
    bin (e.g. all of one GLiM class first), the quota could fill up
    during one bin and start rejecting moderate-cropland points from a
    bin that comes later, even though an earlier bin barely used its
    share. If your negative points were generated in lithology-block
    order, shuffle them (e.g. `random.shuffle(points)` with a fixed
    seed) before calling this with apply_cropland_filter=True so quota
    consumption is spread evenly across lithology classes rather than
    biased by list order.
    """
    #defining the Path for landsat data
    folder = Path(parent_folder)
    folder.mkdir(exist_ok=True)

    #used to keep track of sucessful rows
    successful_rows = []
    failed_samples = []

    # Running counters for the moderate-cropland quota. Only meaningful
    # when apply_cropland_filter=True.
    accepted_total = 0
    accepted_mid_cropland = 0
    accepted_mid_ndvi = 0
    accepted_mid_water = 0

    for i, point in enumerate(points):
        try:
            #These are in EPSG: 4326
            center_lon = float(point[0])
            center_lat = float(point[1])

            #progress check
            if i % 50 == 0:
                print(
                    f"Completed {len(successful_rows)} successful, "
                    f"{len(failed_samples)} failed"
                )

            lon_min, lat_min, lon_max, lat_max = get_bbox(center_lon, center_lat, crop_size_km=(crop_size/1000))

            # -----------------------------------------------------
            # CROPLAND FILTER (negatives only, opt-in)
            #
            # Done BEFORE the Landsat scene fetch since it's a single
            # cheap reduceRegion on a static/near-static image, versus
            # the much heavier scene search + computePixels call below.
            # -----------------------------------------------------
            cropland_fraction = None
            cropland_tier = None

            if apply_cropland_filter:
                roi_check = ee.Geometry.Rectangle(
                    [lon_min, lat_min, lon_max, lat_max]
                )

                try:
                    cropland_fraction = get_cropland_fraction(
                        roi_check, date1, date2,
                        source=cropland_source, scale=cropland_scale,
                    )
                except Exception as e:
                    print(
                        f"Sample {i}: cropland check failed ({e}); "
                        "proceeding without filtering this point."
                    )
                    cropland_fraction = None

                if cropland_fraction is not None:
                    cropland_tier = classify_cropland_tier(
                        cropland_fraction, cropland_low, cropland_high
                    )

                    if cropland_tier == "high":
                        print(
                            f"Sample {i} rejected: cropland_fraction="
                            f"{cropland_fraction:.3f} exceeds high "
                            f"threshold {cropland_high}"
                        )
                        failed_samples.append({
                            "sample_num": i,
                            "reason": f"cropland_high ({cropland_fraction:.3f})",
                        })
                        continue

                    if cropland_tier == "mid":
                        current_mid_ratio = (
                            accepted_mid_cropland / accepted_total
                            if accepted_total > 0 else 0.0
                        )

                        if current_mid_ratio >= cropland_mid_target:
                            print(
                                f"Sample {i} rejected: moderate-cropland "
                                f"quota full ({accepted_mid_cropland}/"
                                f"{accepted_total} = {current_mid_ratio:.3f} "
                                f">= target {cropland_mid_target})"
                            )
                            failed_samples.append({
                                "sample_num": i,
                                "reason": (
                                    f"cropland_mid_quota_full "
                                    f"({cropland_fraction:.3f})"
                                ),
                            })
                            continue

            # -----------------------------------------------------
            # NDVI / WATER FILTERS (negatives only, opt-in)
            #
            # Unlike the cropland check, these require Landsat
            # reflectance, so they are evaluated immediately before
            # the normal scene fetch. They use a +/-30 day composite
            # to avoid making the decision depend on one exact scene.
            # -----------------------------------------------------
            ndvi_mean = None
            water_fraction = None
            ndvi_tier = None
            water_tier = None

            if apply_ndvi_filter or apply_water_filter:
                try:
                    ndvi_mean, water_fraction = get_ndvi_water_fraction(
                        roi_check if apply_cropland_filter else ee.Geometry.Rectangle(
                            [lon_min, lat_min, lon_max, lat_max]
                        ),
                        date1,
                        date2,
                        scale=30,
                    )
                except Exception as e:
                    print(
                        f"Sample {i}: NDVI/water check failed ({e}); "
                        "proceeding without NDVI/water filtering this point."
                    )
                    ndvi_mean = None
                    water_fraction = None

            if apply_ndvi_filter and ndvi_mean is not None:
                # Use mean NDVI as the vegetation score. This is
                # intentionally NOT a pixel-level NDVI hard cutoff.
                ndvi_tier = classify_tier(
                    ndvi_mean, ndvi_low, ndvi_high
                )

                if ndvi_tier == "high":
                    print(
                        f"Sample {i} rejected: mean NDVI="
                        f"{ndvi_mean:.3f} exceeds high threshold "
                        f"{ndvi_high}"
                    )
                    failed_samples.append({
                        "sample_num": i,
                        "reason": f"ndvi_high ({ndvi_mean:.3f})",
                    })
                    continue

                if ndvi_tier == "mid":
                    current_mid_ratio = (
                        accepted_mid_ndvi / accepted_total
                        if accepted_total > 0 else 0.0
                    )

                    if current_mid_ratio >= ndvi_mid_target:
                        print(
                            f"Sample {i} rejected: moderate-NDVI quota full "
                            f"({accepted_mid_ndvi}/{accepted_total} = "
                            f"{current_mid_ratio:.3f} >= target "
                            f"{ndvi_mid_target})"
                        )
                        failed_samples.append({
                            "sample_num": i,
                            "reason": f"ndvi_mid_quota_full ({ndvi_mean:.3f})",
                        })
                        continue

            if apply_water_filter and water_fraction is not None:
                water_tier = classify_tier(
                    water_fraction, water_low, water_high
                )

                if water_tier == "high":
                    print(
                        f"Sample {i} rejected: water_fraction="
                        f"{water_fraction:.3f} exceeds high threshold "
                        f"{water_high}"
                    )
                    failed_samples.append({
                        "sample_num": i,
                        "reason": f"water_high ({water_fraction:.3f})",
                    })
                    continue

                if water_tier == "mid":
                    current_mid_ratio = (
                        accepted_mid_water / accepted_total
                        if accepted_total > 0 else 0.0
                    )

                    if current_mid_ratio >= water_mid_target:
                        print(
                            f"Sample {i} rejected: moderate-water quota full "
                            f"({accepted_mid_water}/{accepted_total} = "
                            f"{current_mid_ratio:.3f} >= target "
                            f"{water_mid_target})"
                        )
                        failed_samples.append({
                            "sample_num": i,
                            "reason": (
                                f"water_mid_quota_full "
                                f"({water_fraction:.3f})"
                            ),
                        })
                        continue

            #retrive cropped Landsat ee.Image object
            latter = findLandsat(lon_min, lat_min, lon_max, lat_max, date1, date2, threshold)

            if latter is None:
                failed_samples.append({"sample_num": i, "reason": "no_landsat_scene"})
                print(f"No Landsat found for sample {i}")
                continue

            qa = latter.select("QA_PIXEL")
            qa_radsat = latter.select("QA_RADSAT")

            # QA_RADSAT saturation bits: B2=1, B4=3, B5=4, B6=5, B7=6.
            b2_not_saturated = qa_radsat.bitwiseAnd(1 << 1).eq(0)
            b4_not_saturated = qa_radsat.bitwiseAnd(1 << 3).eq(0)
            b5_not_saturated = qa_radsat.bitwiseAnd(1 << 4).eq(0)
            b6_not_saturated = qa_radsat.bitwiseAnd(1 << 5).eq(0)
            b7_not_saturated = qa_radsat.bitwiseAnd(1 << 6).eq(0)

            not_saturated = (
                b2_not_saturated
                .And(b4_not_saturated)
                .And(b5_not_saturated)
                .And(b6_not_saturated)
                .And(b7_not_saturated)
            )

            not_fill = qa.bitwiseAnd(1 << 0).eq(0)
            no_dilated_cloud = qa.bitwiseAnd(1 << 1).eq(0)
            no_cirrus = qa.bitwiseAnd(1 << 2).eq(0)
            no_cloud = qa.bitwiseAnd(1 << 3).eq(0)
            no_shadow = qa.bitwiseAnd(1 << 4).eq(0)
            no_snow = qa.bitwiseAnd(1 << 5).eq(0)

            good_mask = (
                not_fill
                .And(no_dilated_cloud)
                .And(no_cirrus)
                .And(no_cloud)
                .And(no_shadow)
                .And(no_snow)
                .And(not_saturated)
            )

            # ---------------------------------------------------------
            # REFLECTANCE
            # ---------------------------------------------------------
            # Landsat Collection 2 Level 2 reflectance:
            # DN * 0.0000275 - 0.2
            band_2 = latter.select("SR_B2").multiply(0.0000275).add(-0.2)
            band_4 = latter.select("SR_B4").multiply(0.0000275).add(-0.2)
            band_5 = latter.select("SR_B5").multiply(0.0000275).add(-0.2)
            band_6 = latter.select("SR_B6").multiply(0.0000275).add(-0.2)
            band_7 = latter.select("SR_B7").multiply(0.0000275).add(-0.2)

            # ---------------------------------------------------------
            # SABIN'S RATIOS
            # ---------------------------------------------------------
            # Layer 1: B4 / B2 -> iron oxides/hydroxides
            # Layer 2: B6 / B7 -> clay-rich minerals
            # Layer 3: B6 / B5 -> ferrous minerals
            #
            # Require positive reflectance in demoinator bands. The 0.01
            # floor also prevents unstable ratios from very small values.
            ratio_valid = (
                band_2.gt(0.01)
                .And(band_4.gt(0.01))
                .And(band_5.gt(0.01))
                .And(band_6.gt(0.01))
                .And(band_7.gt(0.01))
            )

            # The 0.01 floor prevents division by tiny reflectances,
            # but can still produce very large ratios. Cap all three
            # Sabins ratios to remove numerically extreme pixels.
            ratio_values_valid = (
                band_4.divide(band_2).lte(ratio_max)
                .And(band_6.divide(band_7).lte(ratio_max))
                .And(band_6.divide(band_5).lte(ratio_max))
            )

            ratio_valid = ratio_valid.And(ratio_values_valid)

            iron_oxides = band_4.divide(band_2).rename("B4_B2_iron_oxides")
            clay_minerals = band_6.divide(band_7).rename("B6_B7_clay")
            ferrous_minerals = band_6.divide(band_5).rename("B6_B5_ferrous")

            full_mask = good_mask.And(ratio_valid)

            stacked_image = (
                ee.Image.cat([
                    iron_oxides,
                    clay_minerals,
                    ferrous_minerals
                ])
                .updateMask(full_mask)
                .unmask(-9999)
                .rename([
                    "B4_B2_iron_oxides",
                    "B6_B7_clay",
                    "B6_B5_ferrous"
                ])
            )

            #get pixel data into a numpy format
            pixels = ee.data.computePixels({
                'expression': stacked_image,
                'fileFormat':'NUMPY_NDARRAY'
            })

            stacked_array = np.stack([
                pixels["B4_B2_iron_oxides"],
                pixels["B6_B7_clay"],
                pixels["B6_B5_ferrous"]
            ], axis=-1)

            stacked_array = np.where(stacked_array == -9999, np.nan, stacked_array)

            valid_pixels = np.all(np.isfinite(stacked_array), axis=-1)

            final_valid_fraction = valid_pixels.mean()

            if final_valid_fraction < threshold:
                print(
                    f"Sample {i} rejected after final masking: "
                    f"{final_valid_fraction:.3f} valid"
                )
                failed_samples.append({"sample_num": i, "reason": "low_valid_fraction"})
                continue

            stacked_array = np.transpose(
                stacked_array,
                (2, 0, 1)
            )

            file_path = folder / f"sample_{i}.npy"

            # Sample is accepted -- update the moderate-cropland quota
            # counters before writing anything out.
            accepted_total += 1
            if cropland_tier == "mid":
                accepted_mid_cropland += 1
            if ndvi_tier == "mid":
                accepted_mid_ndvi += 1
            if water_tier == "mid":
                accepted_mid_water += 1

            successful_rows.append({
                "sample_num": i,
                "landsat_file": file_path.name,
                "center_lon": center_lon,
                "center_lat": center_lat,
                "final_valid_fraction": final_valid_fraction,
                "cropland_fraction": cropland_fraction,
                "ndvi_mean": ndvi_mean,
                "water_fraction": water_fraction,
            })

            np.save(file_path, stacked_array)

        except Exception as e:
            print(f"Sample {i} failed: {e}")
            failed_samples.append({"sample_num": i, "reason": f"exception: {e}"})
            continue

    pd.DataFrame(successful_rows).to_csv(
        successcsv_name,
        index=False
    )

    pd.DataFrame(failed_samples).to_csv(
        failedcsv_name,
        index=False
    )

    if apply_cropland_filter:
        n_high = sum(
            1 for f in failed_samples
            if str(f.get("reason", "")).startswith("cropland_high")
        )
        n_quota = sum(
            1 for f in failed_samples
            if str(f.get("reason", "")).startswith("cropland_mid_quota_full")
        )
        mid_ratio = (
            accepted_mid_cropland / accepted_total if accepted_total > 0 else 0.0
        )
        print("\n" + "=" * 60)
        print("CROPLAND FILTER SUMMARY")
        print("=" * 60)
        print(f"Accepted: {accepted_total} "
              f"({accepted_mid_cropland} moderate-cropland, "
              f"{mid_ratio:.3f} of accepted vs target {cropland_mid_target})")
        print(f"Rejected for high cropland fraction: {n_high}")
        print(f"Rejected because moderate-cropland quota was full: {n_quota}")

    if apply_ndvi_filter or apply_water_filter:
        n_ndvi_high = sum(
            1 for f in failed_samples
            if str(f.get("reason", "")).startswith("ndvi_high")
        )
        n_ndvi_quota = sum(
            1 for f in failed_samples
            if str(f.get("reason", "")).startswith("ndvi_mid_quota_full")
        )
        n_water_high = sum(
            1 for f in failed_samples
            if str(f.get("reason", "")).startswith("water_high")
        )
        n_water_quota = sum(
            1 for f in failed_samples
            if str(f.get("reason", "")).startswith("water_mid_quota_full")
        )

        print("\n" + "=" * 60)
        print("NDVI / WATER FILTER SUMMARY")
        print("=" * 60)
        if apply_ndvi_filter:
            ndvi_ratio = (
                accepted_mid_ndvi / accepted_total
                if accepted_total > 0 else 0.0
            )
            print(
                f"NDVI: {accepted_mid_ndvi} moderate accepted "
                f"({ndvi_ratio:.3f} of accepted vs target {ndvi_mid_target})"
            )
            print(f"NDVI high rejects: {n_ndvi_high}")
            print(f"NDVI moderate-quota rejects: {n_ndvi_quota}")

        if apply_water_filter:
            water_ratio = (
                accepted_mid_water / accepted_total
                if accepted_total > 0 else 0.0
            )
            print(
                f"Water: {accepted_mid_water} moderate accepted "
                f"({water_ratio:.3f} of accepted vs target {water_mid_target})"
            )
            print(f"Water high rejects: {n_water_high}")
            print(f"Water moderate-quota rejects: {n_water_quota}")


def findLandsat_diagnostic(
    min_lon,
    min_lat,
    max_lon,
    max_lat,
    date1,
    date2,
    threshold
):
    roi = ee.Geometry.Rectangle(
        [min_lon, min_lat, max_lon, max_lat]
    )

    buffer_date1 = ee.Date(date1).advance(-30, "day")
    buffer_date2 = ee.Date(date2).advance(30, "day")

    filtered_l8 = (
        l8_sr
        .filterBounds(roi)
        .filterDate(buffer_date1, buffer_date2)
        .filter(ee.Filter.lt("CLOUD_COVER", 15))
    )

    candidates = (
        filtered_l8
        .sort("CLOUD_COVER")
        .limit(5)
        .map(add_valid_fraction(roi))
    )

    good = candidates.filter(
        ee.Filter.gte("valid_fraction", threshold)
    )

    if good.size().getInfo() == 0:
        return None

    selected = ee.Image(good.first())

    # Retrieve metadata for diagnostics
    metadata = selected.toDictionary([
        "LANDSAT_PRODUCT_ID",
        "DATE_ACQUIRED",
        "CLOUD_COVER",
        "valid_fraction"
    ]).getInfo()

    processed = selected.clipToBoundsAndScale(
        geometry=roi,
        scale=30
    )

    return processed, metadata

def diagnostic_landsat(
    points,
    date1,
    date2,
    crop_size=4000,
    threshold=0.8
):
    print("=" * 80)
    print("LANDSAT DIAGNOSTIC RUN")
    print("=" * 80)

    results = []

    for i, point in enumerate(points):

        print("\n" + "-" * 80)
        print(f"Sample {i}")
        print("-" * 80)

        try:
            center_lon = float(point[0])
            center_lat = float(point[1])

            print(
                f"Center: lon={center_lon:.6f}, "
                f"lat={center_lat:.6f}"
            )

            # Create 4 x 4 km bounding box
            lon_min, lat_min, lon_max, lat_max = get_bbox(
                center_lon,
                center_lat,
                crop_size_km=crop_size / 1000
            )

            print(
                f"ROI: "
                f"lon [{lon_min:.6f}, {lon_max:.6f}], "
                f"lat [{lat_min:.6f}, {lat_max:.6f}]"
            )

            # Find Landsat
            result = findLandsat_diagnostic(
                lon_min,
                lat_min,
                lon_max,
                lat_max,
                date1,
                date2,
                threshold
            )

            if result is None:
                print("RESULT: FAILED - no qualifying Landsat scene")
                results.append({
                    "sample": i,
                    "success": False
                })
                continue

            latter, metadata = result

            # ---------------------------------------------------------
            # Print selected scene information
            # ---------------------------------------------------------

            print(
                f"Scene: {metadata.get('LANDSAT_PRODUCT_ID')}"
            )

            print(
                f"Date: {metadata.get('DATE_ACQUIRED')}"
            )

            print(
                f"Scene cloud cover: "
                f"{metadata.get('CLOUD_COVER'):.2f}%"
            )

            print(
                f"ROI valid fraction: "
                f"{metadata.get('valid_fraction'):.3f}"
            )

            # ---------------------------------------------------------
            # QA MASK
            # ---------------------------------------------------------

            qa = latter.select("QA_PIXEL")
            qa_radsat = latter.select("QA_RADSAT")

            # QA_RADSAT saturation bits: B2=1, B4=3, B5=4, B6=5, B7=6.
            b2_not_saturated = (
                qa_radsat.bitwiseAnd(1 << 1).eq(0)
            )
            b4_not_saturated = (
                qa_radsat.bitwiseAnd(1 << 3).eq(0)
            )
            b5_not_saturated = (
                qa_radsat.bitwiseAnd(1 << 4).eq(0)
            )
            b6_not_saturated = (
                qa_radsat.bitwiseAnd(1 << 5).eq(0)
            )
            b7_not_saturated = (
                qa_radsat.bitwiseAnd(1 << 6).eq(0)
            )

            not_saturated = (
                b2_not_saturated
                .And(b4_not_saturated)
                .And(b5_not_saturated)
                .And(b6_not_saturated)
                .And(b7_not_saturated)
            )

            not_fill = (
                qa.bitwiseAnd(1 << 0).eq(0)
            )

            no_dilated_cloud = (
                qa.bitwiseAnd(1 << 1).eq(0)
            )

            no_cirrus = (
                qa.bitwiseAnd(1 << 2).eq(0)
            )

            no_cloud = (
                qa.bitwiseAnd(1 << 3).eq(0)
            )

            no_shadow = (
                qa.bitwiseAnd(1 << 4).eq(0)
            )

            no_snow = (
                qa.bitwiseAnd(1 << 5).eq(0)
            )

            good_mask = (
                not_fill
                .And(no_dilated_cloud)
                .And(no_cirrus)
                .And(no_cloud)
                .And(no_shadow)
                .And(no_snow)
                .And(not_saturated)
            )

            # ---------------------------------------------------------
            # REFLECTANCE
            # ---------------------------------------------------------
            band_2 = latter.select("SR_B2").multiply(0.0000275).add(-0.2)
            band_4 = latter.select("SR_B4").multiply(0.0000275).add(-0.2)
            band_5 = latter.select("SR_B5").multiply(0.0000275).add(-0.2)
            band_6 = latter.select("SR_B6").multiply(0.0000275).add(-0.2)
            band_7 = latter.select("SR_B7").multiply(0.0000275).add(-0.2)

            # ---------------------------------------------------------
            # SABIN'S RATIOS
            # ---------------------------------------------------------
            # Layer 1: B4 / B2 -> iron oxides/hydroxides
            # Layer 2: B6 / B7 -> clay-rich minerals
            # Layer 3: B6 / B5 -> ferrous minerals
            ratio_valid = (
                band_2.gt(0.01)
                .And(band_4.gt(0.01))
                .And(band_5.gt(0.01))
                .And(band_6.gt(0.01))
                .And(band_7.gt(0.01))
            )

            iron_oxides = band_4.divide(band_2).rename("B4_B2_iron_oxides")
            clay_minerals = band_6.divide(band_7).rename("B6_B7_clay")
            ferrous_minerals = band_6.divide(band_5).rename("B6_B5_ferrous")

            full_mask = (
                good_mask.And(ratio_valid)
            ).rename("valid")

            # ---------------------------------------------------------
            # FINAL VALID FRACTION
            # ---------------------------------------------------------

            final_fraction = full_mask.reduceRegion(
                reducer=ee.Reducer.mean(),
                geometry=ee.Geometry.Rectangle(
                    [lon_min, lat_min, lon_max, lat_max]
                ),
                scale=30,
                maxPixels=1e9
            ).get("valid")

            final_fraction = ee.Number(final_fraction).getInfo()

            print(
                f"Final valid fraction: "
                f"{final_fraction:.3f}"
            )

            # ---------------------------------------------------------
            # STACK
            # ---------------------------------------------------------

            stacked_image = (
                ee.Image.cat([
                    iron_oxides,
                    clay_minerals,
                    ferrous_minerals
                ])
                .updateMask(full_mask)
                .unmask(-9999)
                .rename([
                    "B4_B2_iron_oxides",
                    "B6_B7_clay",
                    "B6_B5_ferrous"
                ])
            )

            # ---------------------------------------------------------
            # GET NUMPY DATA
            # ---------------------------------------------------------

            pixels = ee.data.computePixels({
                "expression": stacked_image,
                "fileFormat": "NUMPY_NDARRAY"
            })

            stacked_array = np.stack([
                pixels["B4_B2_iron_oxides"],
                pixels["B6_B7_clay"],
                pixels["B6_B5_ferrous"]
            ], axis=-1)

            stacked_array = np.where(
                stacked_array == -9999,
                np.nan,
                stacked_array
            )

            stacked_array = np.transpose(
                stacked_array,
                (2, 0, 1)
            )
            valid_pixels = np.all(np.isfinite(stacked_array), axis=0)

            final_valid_fraction = valid_pixels.mean()

            print(f"real_valid_fraction: {final_valid_fraction}")
            # ---------------------------------------------------------
            # ARRAY METRICS
            # ---------------------------------------------------------

            print(
                f"Array shape: {stacked_array.shape}"
            )

            for channel, name in enumerate([
                "B4/B2 iron oxides",
                "B6/B7 clay",
                "B6/B5 ferrous"
            ]):

                data = stacked_array[channel]

                valid = np.isfinite(data)

                valid_fraction_array = valid.mean()

                if valid.any():
                    values = data[valid]

                    print(
                        f"{name:12s}: "
                        f"valid={valid_fraction_array:.3f}, "
                        f"min={values.min():.5f}, "
                        f"max={values.max():.5f}, "
                        f"mean={values.mean():.5f}, "
                        f"median={np.median(values):.5f}"
                    )
                else:
                    print(
                        f"{name:12s}: NO VALID PIXELS"
                    )

            # ---------------------------------------------------------
            # Store result
            # ---------------------------------------------------------

            results.append({
                "sample": i,
                "success": True,
                "date": metadata.get("DATE_ACQUIRED"),
                "cloud_cover": metadata.get("CLOUD_COVER"),
                "qa_valid_fraction": metadata.get(
                    "valid_fraction"
                ),
                "final_valid_fraction": final_fraction,
                "height": stacked_array.shape[1],
                "width": stacked_array.shape[2],
            })

        except Exception as e:

            print(
                f"RESULT: ERROR - {type(e).__name__}: {e}"
            )

            results.append({
                "sample": i,
                "success": False,
                "error": str(e)
            })

    # -------------------------------------------------------------
    # Summary
    # -------------------------------------------------------------

    print("\n")
    print("=" * 80)
    print("DIAGNOSTIC SUMMARY")
    print("=" * 80)

    successful = [
        r for r in results
        if r.get("success", False)
    ]

    failed = len(results) - len(successful)

    print(f"Total samples: {len(results)}")
    print(f"Successful:    {len(successful)}")
    print(f"Failed:        {failed}")

    if successful:

        valid_fractions = [
            r["final_valid_fraction"]
            for r in successful
        ]

        print(
            f"Final valid fraction: "
            f"min={min(valid_fractions):.3f}, "
            f"mean={np.mean(valid_fractions):.3f}, "
            f"max={max(valid_fractions):.3f}"
        )

        print("\nSelected scenes:")

        for r in successful:
            print(
                f"Sample {r['sample']:3d} | "
                f"date={r['date']} | "
                f"cloud={r['cloud_cover']:.1f}% | "
                f"valid={r['final_valid_fraction']:.3f}"
            )

    return results
if __name__ == "__main__":
    #Authentication and stuff
    ee.Authenticate()
    project_ID = "minemodel-501523"
    ee.Initialize(project=project_ID)

    #Load Landsat 8 dataset
    l8_sr = ee.ImageCollection('LANDSAT/LC08/C02/T1_L2')

    #POINT_PATH = Path.cwd().parent / "data_retrival" / "data" / "strong_positives_wkt.csv"
    POINT_PATH = "negative_backfill_candidates.csv"

    point_db = pd.read_csv(POINT_PATH)

    points = []

    for point_WKT in point_db["WKT"]:
        coords = (
            point_WKT
            .replace("POINT (", "")
            .replace(")", "")
            .split()
        )

        points.append([
            float(coords[0]),
            float(coords[1])
        ])

    print(f"total of {len(points)} points")
    """
    diagnostic_landsat(
        points,
        date1="2025-01-01",
        date2="2026-01-01"
    )
    """

    """
    import random
    random.seed(42)
    random.shuffle(points)
    # VALUE dataset: NDVI & NDWI filter. No need for cropland
    getLandsat(
        points,
        "value_landsat_nw",
        "value_success_nw.csv",
        "value_fail_nw.csv",
        date1="2025-01-01",
        date2="2026-01-01",
        crop_size=4000,
        threshold=0.8,
        apply_ndvi_filter=True,
        apply_water_filter=True,
        ratio_max=20.0
    )
    """

    # NEGATIVE dataset: opt in to the cropland filter. negative
    # points were generated grouped by GLiM lithology bin, shuffle them
    # first so the moderate-cropland quota doesn't get consumed
    # unevenly across bins (see getLandsat's docstring).
    import random
    random.seed(42)
    random.shuffle(points)

    getLandsat(
        points,
        "negative_landsat_backfill",
        "negative_success_backfill.csv",
        "negative_fail_backfill.csv",
        date1="2025-01-01",
        date2="2026-01-01",
        crop_size=4000,
        threshold=0.8,
        apply_cropland_filter=True,
        cropland_source="worldcover",
        apply_ndvi_filter=True,
        apply_water_filter=True,
        ratio_max=20.0,
    )
