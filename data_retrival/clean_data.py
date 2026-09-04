import json
from pathlib import Path
from collections import defaultdict

# Configuration
INPUT_FILE = "valid_inSAR_pairs.json"
OUTPUT_FILE = "valid_inSAR_pairs_best_per_point.json"

MAX_PERPENDICULAR_BASELINE = 150

# Optional temporal filter.
# Set to None to NOT impose a temporal-baseline limit.
MAX_TEMPORAL_BASELINE = None

# JSON helpers
def save_json(data, filename):
    """
    Safely save JSON using a temporary file.
    """

    filename = Path(filename)

    temp_file = filename.with_suffix(
        filename.suffix + ".tmp"
    )

    with open(temp_file, "w") as f:
        json.dump(
            data,
            f,
            indent=2
        )

    temp_file.replace(filename)


# Pair quality assessment
def pair_quality(pair):
    """
    Return a ranking tuple for an InSAR pair.

    Lower is better.

    Priority:
        1. Smaller absolute perpendicular baseline
        2. Smaller absolute temporal baseline
        3. Smaller absolute days_apart

    The first criterion is the most important because the
    perpendicular-baseline filter is one of the primary
    geometric constraints on the pair.
    """

    perpendicular = pair.get("perpendicular_baseline")

    temporal = pair.get("temporal_baseline")

    days_apart = pair.get("days_apart")

    # Missing values are placed at the end.
    perpendicular_score = (
        abs(perpendicular)
        if perpendicular is not None
        else float("inf")
    )

    temporal_score = (
        abs(temporal)
        if temporal is not None
        else float("inf")
    )

    days_score = (
        abs(days_apart)
        if days_apart is not None
        else float("inf")
    )

    return (
        perpendicular_score,
        temporal_score,
        days_score,
    )


# ============================================================
# Main selection
# ============================================================

def main():

    # Load original JSON
    with open(INPUT_FILE, "r") as f:
        records = json.load(f)

    print("=" * 60)
    print("BEST InSAR PAIR PER POINT")
    print("=" * 60)

    print(
        f"Original records: "
        f"{len(records):,}"
    )

    # Step 1: Apply perpendicular-baseline filter
    filtered_records = []

    skipped_perpendicular = 0
    skipped_temporal = 0

    for pair in records:

        perpendicular = pair.get(
            "perpendicular_baseline"
        )

        if perpendicular is None:
            skipped_perpendicular += 1
            continue

        if abs(perpendicular) > MAX_PERPENDICULAR_BASELINE:
            skipped_perpendicular += 1
            continue

        # ----------------------------------------------------
        # Optional temporal-baseline filter
        # ----------------------------------------------------

        if MAX_TEMPORAL_BASELINE is not None:

            temporal = pair.get(
                "temporal_baseline"
            )

            if temporal is None:
                skipped_temporal += 1
                continue

            if abs(temporal) > MAX_TEMPORAL_BASELINE:
                skipped_temporal += 1
                continue

        filtered_records.append(pair)

    print(
        f"After perpendicular filtering: "
        f"{len(filtered_records):,}"
    )

    if MAX_TEMPORAL_BASELINE is not None:

        print(
            f"Temporal baseline limit: "
            f"{MAX_TEMPORAL_BASELINE} days"
        )

        print(
            f"After temporal filtering: "
            f"{len(filtered_records):,}"
        )

    # Build point -> candidate pairs mapping
    point_candidates = defaultdict(list)

    for pair in filtered_records:

        points = pair.get(
            "points",
            []
        )

        for point in points:

            point_candidates[str(point)].append(
                pair
            )

    print(
        f"Unique points before best-pair selection: "
        f"{len(point_candidates):,}"
    )

    # Select the best pair for every point
    selected_pairs = {}

    for point, candidates in point_candidates.items():

        best_pair = min(
            candidates,
            key=pair_quality
        )

        pair_key = (
            best_pair["reference_scene"],
            best_pair["second_scene"]
        )

        if pair_key not in selected_pairs:

            # Copy the entire original pair structure.
            selected_pairs[pair_key] = {
                "reference_scene": (
                    best_pair["reference_scene"]
                ),

                "second_scene": (
                    best_pair["second_scene"]
                ),

                "days_apart": (
                    best_pair.get("days_apart")
                ),

                "temporal_baseline": (
                    best_pair.get("temporal_baseline")
                ),

                "perpendicular_baseline": (
                    best_pair.get(
                        "perpendicular_baseline"
                    )
                ),

                "direction": (
                    best_pair.get("direction")
                ),

                "points": [],

                "polarization": (
                    best_pair.get("polarization")
                ),
            }

        # Add this point to the best pair
        selected_pairs[pair_key]["points"].append(point)

    # Sort points within each pair
    final_records = list(selected_pairs.values())

    for pair in final_records:

        # Remove duplicates
        pair["points"] = sorted(
            set(pair["points"]),
            key=lambda x: int(x)
            if str(x).isdigit()
            else str(x)
        )

    # Sort output for reproducibility
    final_records.sort(
        key=lambda pair: (
            pair["reference_scene"],
            pair["second_scene"]
        )
    )

    # Validation
    all_points = []

    for pair in final_records:
        all_points.extend(pair["points"])

    unique_points = set(all_points)

    # Check for repeated points.
    if len(all_points) != len(unique_points):

        raise RuntimeError(
            "ERROR: A point appears more than once "
            "in the final dataset."
        )

    # Check for duplicate scene pairs.
    scene_pairs = [
        (
            pair["reference_scene"],
            pair["second_scene"]
        )
        for pair in final_records
    ]

    if len(scene_pairs) != len(set(scene_pairs)):

        raise RuntimeError(
            "ERROR: Duplicate scene pairs exist "
            "in the final dataset."
        )

    # Check perpendicular-baseline constraint.
    bad_perpendicular = [
        pair
        for pair in final_records
        if (
            pair["perpendicular_baseline"] is None
            or
            abs(pair["perpendicular_baseline"])
            > MAX_PERPENDICULAR_BASELINE
        )
    ]

    if bad_perpendicular:

        raise RuntimeError(
            "ERROR: Final dataset contains pairs "
            "outside the perpendicular-baseline limit."
        )

    # Check temporal constraint if enabled.
    if MAX_TEMPORAL_BASELINE is not None:

        bad_temporal = [
            pair
            for pair in final_records
            if (
                pair["temporal_baseline"] is None
                or
                abs(pair["temporal_baseline"])
                > MAX_TEMPORAL_BASELINE
            )
        ]

        if bad_temporal:

            raise RuntimeError(
                "ERROR: Final dataset contains pairs "
                "outside the temporal-baseline limit."
            )

    # Step 7: Save
    save_json(
        final_records,
        OUTPUT_FILE
    )

    # Final report
    print("\n" + "=" * 60)
    print("SELECTION COMPLETE")
    print("=" * 60)

    print(
        f"Original records: "
        f"{len(records):,}"
    )

    print(
        f"Records after Bperp filter: "
        f"{len(filtered_records):,}"
    )

    print(
        f"Final InSAR jobs/pairs: "
        f"{len(final_records):,}"
    )

    print(
        f"Final unique points: "
        f"{len(unique_points):,}"
    )

    print(
        f"Perpendicular pairs skipped: "
        f"{skipped_perpendicular:,}"
    )

    if MAX_TEMPORAL_BASELINE is not None:

        print(
            f"Temporal pairs skipped: "
            f"{skipped_temporal:,}"
        )

    print(
        f"\nOutput file: "
        f"{OUTPUT_FILE}"
    )

    print("=" * 60)

# main
if __name__ == "__main__":
    main()
