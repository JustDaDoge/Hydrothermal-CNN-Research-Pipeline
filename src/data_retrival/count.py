import json
from pathlib import Path

# ============================================================
# Configuration
# ============================================================

INPUT_FILE = "valid_inSAR_pairs_best_per_point.json"

MAX_PERPENDICULAR_BASELINE = 150


# ============================================================
# Main
# ============================================================

def main():

    input_path = Path(INPUT_FILE)

    if not input_path.exists():
        raise FileNotFoundError(
            f"Could not find: {input_path.resolve()}"
        )

    # --------------------------------------------------------
    # Load JSON
    # --------------------------------------------------------

    with open(input_path, "r") as f:
        records = json.load(f)

    print("=" * 60)
    print("InSAR POINT COUNTER")
    print("=" * 60)

    print(f"Total JSON records: {len(records):,}")

    # --------------------------------------------------------
    # Count all unique points
    # --------------------------------------------------------

    all_points = set()

    for record in records:
        for point in record.get("points", []):
            all_points.add(str(point))

    print(f"Unique points (no filtering): {len(all_points):,}")

    # --------------------------------------------------------
    # Apply perpendicular-baseline filter
    # --------------------------------------------------------

    filtered_records = []

    for record in records:

        perpendicular = record.get(
            "perpendicular_baseline"
        )

        if perpendicular is None:
            continue

        if abs(perpendicular) <= MAX_PERPENDICULAR_BASELINE:
            filtered_records.append(record)

    # --------------------------------------------------------
    # Count unique points after filtering
    # --------------------------------------------------------

    filtered_points = set()

    for record in filtered_records:
        for point in record.get("points", []):
            filtered_points.add(str(point))

    print(
        f"Records after |Bperp| <= "
        f"{MAX_PERPENDICULAR_BASELINE} m: "
        f"{len(filtered_records):,}"
    )

    print(
        f"Unique points after perpendicular filtering: "
        f"{len(filtered_points):,}"
    )

    # --------------------------------------------------------
    # Count how many points appear multiple times
    # --------------------------------------------------------

    point_occurrences = {}

    for record in filtered_records:

        for point in record.get("points", []):

            point = str(point)

            point_occurrences[point] = (
                point_occurrences.get(point, 0) + 1
            )

    repeated_points = {
        point: count
        for point, count in point_occurrences.items()
        if count > 1
    }

    print(
        f"Points appearing more than once: "
        f"{len(repeated_points):,}"
    )

    # --------------------------------------------------------
    # Total point occurrences
    # --------------------------------------------------------

    total_occurrences = sum(
        point_occurrences.values()
    )

    print(
        f"Total point occurrences after filtering: "
        f"{total_occurrences:,}"
    )

    # --------------------------------------------------------
    # Summary
    # --------------------------------------------------------

    print("\n" + "=" * 60)
    print("SUMMARY")
    print("=" * 60)

    print(
        f"Unique points before filtering: "
        f"{len(all_points):,}"
    )

    print(
        f"Unique points after |Bperp| <= "
        f"{MAX_PERPENDICULAR_BASELINE} m: "
        f"{len(filtered_points):,}"
    )

    print(
        f"Repeated points: "
        f"{len(repeated_points):,}"
    )

    print("=" * 60)


if __name__ == "__main__":
    main()
