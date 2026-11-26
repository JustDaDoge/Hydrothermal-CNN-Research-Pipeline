import json
import time
from pathlib import Path

import asf_search as asf



# Configuration
INPUT_FILE = "burst_candidates_burst_centric.json"

OUTPUT_FILE = "valid_inSAR_pairs.json"

# Checkpoint files
PAIR_CHECKPOINT = "get_matching_pairs_checkpoint.json"
POLARIZATION_CHECKPOINT = "polarization_checkpoint.json"

MIN_DAYS = 6
MAX_DAYS = 18

# Number of matching scenes to retain for each burst.
MAX_PAIRS_PER_BURST = 2

# ASF requires that polarizations are either VV and HH and must match.
ALLOWED_POLARIZATIONS = {
    "VV",
    "HH",
}

# Small delay between ASF requests.
REQUEST_DELAY = 0.05



# JSON Helpers
def save_json(data, filename):
    """
    Safely save JSON.

    Writes to a temporary file first and then replaces the
    target file. This reduces the chance of ending up with
    a corrupted checkpoint if the program is interrupted
    during a write.
    """

    filename = Path(filename)
    temp_file = filename.with_suffix(
        filename.suffix + ".tmp"
    )

    with open(temp_file, "w") as f:
        json.dump(
            data,
            f,
            indent=2,
        )

    temp_file.replace(filename)


def load_json(filename, default=None):
    """
    Load JSON if it exists.

    Returns default if the file does not exist.
    """

    filename = Path(filename)

    if not filename.exists():
        return default

    with open(filename, "r") as f:
        return json.load(f)

# Load burst candidates
def load_burst_candidates(filename):
    """
    Load the burst-centric candidate file.

    Expected structure:

    {
        "points": {
            "point_id": {
                "center_lon": ...,
                "center_lat": ...,
                "avg_ndvi": ...
            }
        },

        "bursts": [
            {
                "burst_id": "...",
                "file_id": "...",
                "footprint": {...},
                "points": [...]
            }
        ]
    }
    """

    data = load_json(filename)

    if data is None:
        raise FileNotFoundError(
            f"Could not find {filename}"
        )

    if "bursts" not in data:
        raise ValueError(
            "Input file does not contain a 'bursts' field."
        )

    if "points" not in data:
        raise ValueError(
            "Input file does not contain a 'points' field."
        )

    return data

# Matching pair checkpoint
def load_pair_checkpoint(filename):
    """
    Load the matching-pair checkpoint.

    Structure:

    {
        "completed_bursts": [...],

        "pairs": [...]
    }
    """

    checkpoint = load_json(filename)

    if checkpoint is None:
        checkpoint = {
            "completed_bursts": [],
            "pairs": [],
        }

    checkpoint.setdefault(
        "completed_bursts",
        []
    )

    checkpoint.setdefault(
        "pairs",
        []
    )

    return checkpoint

# Find matching pairs
def get_matching_pairs(
    burst_candidates,
    max_pairs_per_burst=MAX_PAIRS_PER_BURST,
):
    """
    Find compatible SAR scenes for every unique burst.
    """

    bursts = burst_candidates["bursts"]

    checkpoint = load_pair_checkpoint(
        PAIR_CHECKPOINT
    )

    completed_bursts = set(
        checkpoint["completed_bursts"]
    )

    pairs = checkpoint["pairs"]

    print(
        f"Total unique bursts: "
        f"{len(bursts):,}"
    )

    print(
        f"Already completed: "
        f"{len(completed_bursts):,}"
    )

    print(
        f"Existing matching pairs: "
        f"{len(pairs):,}"
    )

    for i, burst in enumerate(bursts, start=1):

        burst_id = burst["burst_id"]
        reference_scene = burst["file_id"]

        #skip if already in checkpoint
        if burst_id in completed_bursts:

            print(
                f"[{i:,}/{len(bursts):,}] "
                f"SKIP {burst_id} "
                f"(already completed)"
            )

            continue

        print(
            f"\n[{i:,}/{len(bursts):,}] "
            f"Processing {burst_id}"
        )

        print(
            f"  Reference scene: {reference_scene}"
        )

        print(
            f"  Points covered: "
            f"{len(burst['points'])}"
        )

        try:

            stack = asf.stack_from_id(reference_scene)

            candidates = []

            for product in stack:

                properties = product.properties

                temporal = properties.get(
                    "temporalBaseline"
                )

                perpendicular = properties.get(
                    "perpendicularBaseline"
                )

                file_id = properties.get(
                    "fileID"
                )

                if (
                    temporal is None
                    or perpendicular is None
                    or file_id is None
                ):
                    continue

                temporal_abs = abs(
                    temporal
                )

                if not (
                    MIN_DAYS
                    <= temporal_abs
                    <= MAX_DAYS
                ):
                    continue

                candidates.append(
                    {
                        "file_id": file_id,
                        "temporal_baseline": temporal,
                        "perpendicular_baseline": (
                            perpendicular
                        ),
                    }
                )

            # Closest temporal separation first.
            candidates.sort(
                key=lambda x: abs(
                    x["temporal_baseline"]
                )
            )

            candidates = candidates[
                :max_pairs_per_burst
            ]

            # Add matching pairs
            for candidate in candidates:

                pairs.append(
                    {
                        "reference_scene": reference_scene,
                        "second_scene": candidate["file_id"],
                        "days_apart": abs(candidate["temporal_baseline"]),
                        "temporal_baseline": candidate["temporal_baseline"],
                        "perpendicular_baseline": (candidate["perpendicular_baseline"]),
                        "direction": (
                            "past"
                            if candidate[
                                "temporal_baseline"
                            ] < 0
                            else "future"
                        ),

                        # Preserve every point that can
                        # potentially use this pair.
                        "points": list(burst["points"]),
                    }
                )

            print(
                f"  Matching pairs found: "
                f"{len(candidates)}"
            )

            # Mark bursts as complete
            completed_bursts.add(
                burst_id
            )

            checkpoint = {
                "completed_bursts": sorted(
                    completed_bursts
                ),
                "pairs": pairs,
            }

            save_json(
                checkpoint,
                PAIR_CHECKPOINT,
            )

            print(
                f"  Checkpoint saved."
            )

        except Exception as e:

            print(
                f"  ERROR processing "
                f"{burst_id}: {e}"
            )

            print(
                "  This burst was NOT marked "
                "complete."
            )

            print(
                "  It will be retried on the "
                "next run."
            )

            # Do not mark this burst complete.
            # Continue to the next burst rather
            # than destroying the entire run.
            continue

        # prevent crashing ASF
        time.sleep(
            REQUEST_DELAY
        )

    print(
        "\nMatching-pair search complete."
    )

    return pairs

# Polarization
def get_polarization(granule_id):
    """
    Retrieve polarization for one ASF granule.
    """

    results = asf.search(
        granule_list=[
            granule_id
        ]
    )

    if not results:
        return None

    return results[0].properties.get(
        "polarization"
    )

#checkpoint for polarization
def load_polarization_checkpoint():
    """
    Load polarization checkpoint.

    Structure:

    {
        "checked_pairs": [...],
        "valid_pairs": [...],
        "polarization_cache": {
            "scene_id": "VV"
        }
    }
    """

    checkpoint = load_json(
        POLARIZATION_CHECKPOINT
    )

    if checkpoint is None:

        checkpoint = {
            "checked_pairs": [],
            "valid_pairs": [],
            "polarization_cache": {},
        }

    checkpoint.setdefault(
        "checked_pairs",
        []
    )

    checkpoint.setdefault(
        "valid_pairs",
        []
    )

    checkpoint.setdefault(
        "polarization_cache",
        {}
    )

    return checkpoint


def pair_key(pair):
    """
    Create a unique key for a pair.

    Points are intentionally NOT included because multiple
    points can legitimately share the same SAR pair.
    """

    return (
        pair["reference_scene"],
        pair["second_scene"],
    )


def filter_polarization(pairs):
    """
    Filter pairs by matching polarization.

    This stage is independently checkpointed.
    """

    checkpoint = load_polarization_checkpoint()

    checked_pairs = set(
        tuple(x)
        for x in checkpoint[
            "checked_pairs"
        ]
    )

    valid_pairs = checkpoint[
        "valid_pairs"
    ]

    polarization_cache = checkpoint[
        "polarization_cache"
    ]

    print(
        f"\nPolarization stage:"
    )

    print(
        f"Total pairs: "
        f"{len(pairs):,}"
    )

    print(
        f"Already checked: "
        f"{len(checked_pairs):,}"
    )

    print(
        f"Already valid: "
        f"{len(valid_pairs):,}"
    )

    for i, pair in enumerate(pairs, start=1):

        key = pair_key(pair)

        if key in checked_pairs:

            print(
                f"[{i:,}/{len(pairs):,}] "
                f"SKIP "
                f"{key[0]} ↔ {key[1]}"
            )

            continue

        reference = pair[
            "reference_scene"
        ]

        second = pair[
            "second_scene"
        ]

        print(
            f"[{i:,}/{len(pairs):,}] "
            f"{reference} ↔ {second}"
        )

        try:

            # Reference polarization
            if reference not in polarization_cache:

                polarization_cache[
                    reference
                ] = get_polarization(
                    reference
                )

            # Second-scene polarization
            if second not in polarization_cache:

                polarization_cache[
                    second
                ] = get_polarization(
                    second
                )

            p1 = polarization_cache[
                reference
            ]

            p2 = polarization_cache[
                second
            ]

            print(
                f"  Polarization: "
                f"{p1} / {p2}"
            )

            if (
                p1 == p2
                and p1 in ALLOWED_POLARIZATIONS
            ):

                pair_copy = dict(pair)

                pair_copy[
                    "polarization"
                ] = p1

                valid_pairs.append(
                    pair_copy
                )

                print(
                    "  VALID"
                )

            else:

                print(
                    "  INVALID"
                )

            # Mark pair checked
            checked_pairs.add(
                key
            )

            checkpoint = {
                "checked_pairs": [
                    list(x)
                    for x in sorted(
                        checked_pairs
                    )
                ],
                "valid_pairs": valid_pairs,
                "polarization_cache": (
                    polarization_cache
                ),
            }

            save_json(
                checkpoint,
                POLARIZATION_CHECKPOINT,
            )

        except Exception as e:

            print(f"ERROR: {e}")

            continue

        time.sleep(
            REQUEST_DELAY
        )

    return valid_pairs

# Removing duplicates
def remove_duplicate_pairs(pairs):
    """
    Remove duplicate reference/second-scene pairs.

    Multiple points sharing a pair are NOT duplicates.
    """

    seen = set()
    unique_pairs = []

    for pair in pairs:

        key = pair_key(pair)

        if key in seen:
            continue

        seen.add(key)

        unique_pairs.append(
            pair
        )

    return unique_pairs



# Main
def main():

    print(
        "=========================================="
    )

    print(
        "get_matching_id.py"
    )

    print(
        "=========================================="
    )

    # Loading
    burst_candidates = (
        load_burst_candidates(
            INPUT_FILE
        )
    )

    print(
        f"Unique points: "
        f"{len(burst_candidates['points']):,}"
    )

    print(
        f"Unique bursts: "
        f"{len(burst_candidates['bursts']):,}"
    )

    # MATCHING PAIRS
    pairs = get_matching_pairs(
        burst_candidates
    )

    # Deduplicate
    pairs = remove_duplicate_pairs(
        pairs
    )

    print(
        f"\nUnique matching pairs: "
        f"{len(pairs):,}"
    )

    # Save an intermediate result too.
    save_json(
        pairs,
        "matching_pairs_complete.json",
    )

    # Polarization
    valid_pairs = filter_polarization(
        pairs
    )

    # Final output
    save_json(
        valid_pairs,
        OUTPUT_FILE,
    )

    print(
        "\n=========================================="
    )

    print(
        "COMPLETE"
    )

    print(
        f"Valid pairs: "
        f"{len(valid_pairs):,}"
    )

    print(
        f"Output: "
        f"{OUTPUT_FILE}"
    )

    print(
        "=========================================="
    )


if __name__ == "__main__":
    main()
