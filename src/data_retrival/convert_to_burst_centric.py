import json
from pathlib import Path


INPUT_FILE = "burst_candidates.json"
OUTPUT_FILE = "burst_candidates_burst_centric.json"


def add_point(point_lookup, point_id, point_data):
    """
    Add a point to the global point lookup.

    If the point already exists, keep the first coordinate/NDVI
    information and do not overwrite it.
    """

    point_id = str(point_id)

    if point_id not in point_lookup:
        point_lookup[point_id] = {
            "center_lon": float(point_data["center_lon"]),
            "center_lat": float(point_data["center_lat"]),
            "avg_ndvi": (
                float(point_data["avg_ndvi"])
                if point_data.get("avg_ndvi") is not None
                else None
            ),
        }


def convert_point_centric(data):
    """
    Convert:

        point -> bursts

    into:

        points lookup
        +
        bursts -> point IDs
    """

    point_lookup = {}
    burst_lookup = {}

    # Handle either:
    #
    # [
    #   {...},
    #   {...}
    # ]
    #
    # or:
    #
    # {
    #   "points": [...]
    # }
    if isinstance(data, list):
        point_records = data

    elif isinstance(data, dict) and "points" in data:
        point_records = data["points"]

    else:
        raise ValueError(
            "Could not find point-centric records. "
            "Expected a list or an object containing 'points'."
        )

    for point in point_records:

        point_id = str(point["id"])

        add_point(
            point_lookup,
            point_id,
            point,
        )

        for burst in point.get("bursts", []):

            burst_id = burst["burst_id"]

            if burst_id not in burst_lookup:

                burst_lookup[burst_id] = {
                    "burst_id": burst_id,
                    "file_id": burst["file_id"],
                    "footprint": burst["footprint"],
                    "points": [],
                }

            # Avoid duplicate point/burst associations.
            if point_id not in burst_lookup[burst_id]["points"]:
                burst_lookup[burst_id]["points"].append(point_id)

    # Convert dictionary to list for cleaner JSON.
    bursts = list(burst_lookup.values())

    # Sort for reproducibility.
    bursts.sort(
        key=lambda x: x["burst_id"]
    )

    for burst in bursts:
        burst["points"].sort()

    return {
        "points": point_lookup,
        "bursts": bursts,
    }


def validate_output(output):
    """
    Basic integrity checks.
    """

    points = output["points"]
    bursts = output["bursts"]

    burst_ids = set()
    associations = set()

    for burst in bursts:

        burst_id = burst["burst_id"]

        if burst_id in burst_ids:
            raise ValueError(
                f"Duplicate burst ID after conversion: {burst_id}"
            )

        burst_ids.add(burst_id)

        for point_id in burst["points"]:

            if point_id not in points:
                raise ValueError(
                    f"Burst {burst_id} references unknown "
                    f"point {point_id}"
                )

            association = (
                burst_id,
                point_id,
            )

            if association in associations:
                raise ValueError(
                    f"Duplicate burst/point association: "
                    f"{burst_id} / {point_id}"
                )

            associations.add(association)

    print("\nValidation successful.")
    print(f"Unique points: {len(points):,}")
    print(f"Unique bursts: {len(bursts):,}")
    print(
        f"Unique burst/point associations: "
        f"{len(associations):,}"
    )

    if bursts:
        avg_points = (
            len(associations) / len(bursts)
        )

        print(
            f"Average points per burst: "
            f"{avg_points:.2f}"
        )

        max_burst = max(
            bursts,
            key=lambda x: len(x["points"])
        )

        print(
            f"Most-used burst: "
            f"{max_burst['burst_id']} "
            f"({len(max_burst['points'])} points)"
        )


def main():

    input_path = Path(INPUT_FILE)
    output_path = Path(OUTPUT_FILE)

    print(f"Reading {input_path}...")

    with open(input_path, "r") as f:
        data = json.load(f)

    print("Converting...")

    output = convert_point_centric(data)

    validate_output(output)

    with open(output_path, "w") as f:
        json.dump(
            output,
            f,
            indent=2,
        )

    print(
        f"\nSaved burst-centric file to:\n"
        f"{output_path}"
    )


if __name__ == "__main__":
    main()
