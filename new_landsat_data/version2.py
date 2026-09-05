import ee
import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F
from pathlib import Path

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

def getLandsat(points, parent_folder, successcsv_name, failedcsv_name, date1, date2, crop_size=4000, threshold=0.8):
    #defining the Path for landsat data
    folder = Path(parent_folder)
    folder.mkdir(exist_ok=True)

    #used to keep track of sucessful rows
    successful_rows = []
    failed_samples = []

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

            #retrive cropped Landsat ee.Image object
            latter = findLandsat(lon_min, lat_min, lon_max, lat_max, date1, date2, threshold)

            if latter is None:
                failed_samples.append(i)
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
                failed_samples.append(i)
                continue

            stacked_array = np.transpose(
                stacked_array,
                (2, 0, 1)
            )

            file_path = folder / f"sample_{i}.npy"

            successful_rows.append({
                "sample_num": i,
                "landsat_file": file_path.name,
                "center_lon": center_lon,
                "center_lat": center_lat,
                "final_valid_fraction": final_valid_fraction
            })

            np.save(file_path, stacked_array)

        except Exception as e:
            print(f"Sample {i} failed: {e}")
            failed_samples.append(i)
            continue

    pd.DataFrame(successful_rows).to_csv(
        successcsv_name,
        index=False
    )

    pd.DataFrame({"sample_num": failed_samples}).to_csv(
        failedcsv_name,
        index=False
    )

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

    POINT_PATH = Path.cwd().parent / "data_retrival" / "data" / "negative_points_new.csv"

    point_db = pd.read_csv(POINT_PATH)

    points = []

    for point_WKT in point_db["WKT"].sample(16200, random_state=42):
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

    getLandsat(
        points,
        "new_negative_landsat",
        "negative_success.csv",
        "negative_fail.csv",
        date1="2025-01-01",
        date2="2026-01-01",
        crop_size=4000,
        threshold=0.8
    )
