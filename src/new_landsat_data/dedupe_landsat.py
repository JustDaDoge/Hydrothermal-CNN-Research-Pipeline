"""
dedupe_landsat_dataset.py

Find and remove exact-duplicate samples from one or more folders of
per-sample .npy files (each shaped (3, H, W), as produced by
process_landsat_sabins.py).

A "duplicate" here means byte-identical array content (NaNs included,
handled correctly -- NaN != NaN normally, so raw NaN patterns are
canonicalized before hashing). Two samples with different filenames but
the same pixel content count as duplicates.

WHAT IT DOES
------------
1. Hashes every sample in each folder you pass.
2. Within each folder, groups files by hash. For every group with more
   than one file, keeps exactly one ("the survivor") and removes the
   rest.
3. Survivor choice (highest valid-pixel fraction first, then
   lexicographically-first filename as a tiebreak) so you don't
   accidentally keep the copy with more NaNs.
4. By default, "removing" MOVES duplicates into a `duplicates_removed/`
   subfolder next to your data (nothing is destroyed) and writes a CSV
   manifest of exactly what happened. Pass --hard-delete to actually
   delete them instead once you're confident.
5. Defaults to --dry-run (report only, touches nothing on disk). You
   must pass --execute to actually move/delete anything.
6. If you pass --metadata-csv, matching rows for removed files are
   dropped from a copy of that CSV (e.g. the success CSV that
   getLandsat()/diagnostic_landsat() write, which has a
   filename-like column) so your metadata stays in sync with what's
   left on disk. Your original CSV is never edited in place; a new
   "<name>_deduped.csv" is written next to it.
7. Also reports (but does NOT touch) cross-folder duplicates, i.e. a
   sample whose content appears in BOTH your value and negative
   folders. That's a labeling problem, not a within-class duplicate
   problem, and should not be auto-resolved -- inspect those manually.

USAGE
-----
Dry run first (always do this):
    python dedupe_landsat_dataset.py \
        --dir /path/to/landsat_value_processed_sc \
        --dir /path/to/landsat_negative_processed_sc

Then actually remove (soft, moves to duplicates_removed/):
    python dedupe_landsat_dataset.py \
        --dir /path/to/landsat_value_processed_sc \
        --dir /path/to/landsat_negative_processed_sc \
        --execute

Permanently delete instead of moving:
    python dedupe_landsat_dataset.py \
        --dir /path/to/landsat_value_processed_sc \
        --execute --hard-delete

Also sync a metadata CSV (repeat --metadata-csv once per --dir, in the
same order, or omit for dirs that have none):
    python dedupe_landsat_dataset.py \
        --dir /path/to/landsat_value_processed_sc \
        --metadata-csv /path/to/value_success.csv \
        --execute
"""

import argparse
import csv
import hashlib
import shutil
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np


def hash_and_quality(path):
    """
    Load one .npy file and return (hash, valid_fraction, shape, error).
    On load failure, hash/valid_fraction/shape are None and error is set.
    """
    try:
        arr = np.load(path)
    except Exception as e:
        return None, None, None, f"failed to load: {e}"

    if arr.ndim != 3 or arr.shape[0] != 3:
        return None, None, None, f"unexpected shape {arr.shape}, expected (3, H, W)"

    canon = np.nan_to_num(arr.astype(np.float64, copy=False), nan=-99999.0)
    h = hashlib.md5(canon.tobytes()).hexdigest()
    valid_fraction = float(np.isfinite(arr).mean())
    return h, valid_fraction, arr.shape, None


def scan_folder(folder):
    """
    Returns a dict: hash -> list of dicts with keys
        path, valid_fraction, shape
    Also returns a list of (filename, error) for files that failed to load.
    """
    folder = Path(folder)
    files = sorted(folder.glob("*.npy"))
    if not files:
        raise FileNotFoundError(f"No .npy files found in {folder}")

    groups = defaultdict(list)
    errors = []

    for f in files:
        h, valid_frac, shape, err = hash_and_quality(f)
        if err is not None:
            errors.append((f.name, err))
            continue
        groups[h].append({"path": f, "valid_fraction": valid_frac, "shape": shape})

    return groups, errors


def pick_survivor(entries):
    """
    Given a list of entries that are all byte-identical content, pick
    which one to keep: highest valid_fraction, tie-broken by
    lexicographically-first filename (so the choice is deterministic).
    """
    return sorted(
        entries,
        key=lambda e: (-e["valid_fraction"], e["path"].name),
    )[0]


def dedupe_folder(folder, execute, hard_delete, manifest_rows):
    """
    Processes a single folder. Appends rows to `manifest_rows` (shared
    across all folders processed in this run) describing every
    kept/removed file. Returns:
        removed_filenames: set of filenames removed from THIS folder
        hash_lookup: dict hash -> survivor filename, for cross-folder
                     duplicate reporting
    """
    folder = Path(folder)
    print(f"\n{'=' * 70}")
    print(f"Scanning: {folder}")
    print("=" * 70)

    groups, errors = scan_folder(folder)

    if errors:
        print(f"  WARNING: {len(errors)} files failed to load/parse and were "
              f"skipped entirely (left untouched):")
        for name, err in errors[:10]:
            print(f"    {name}: {err}")
        if len(errors) > 10:
            print(f"    ... and {len(errors) - 10} more")

    total_files = sum(len(v) for v in groups.values())
    dup_groups = {h: v for h, v in groups.items() if len(v) > 1}
    n_dupe_copies = sum(len(v) - 1 for v in dup_groups.values())

    print(f"  Total loadable files: {total_files}")
    print(f"  Unique content hashes: {len(groups)}")
    print(f"  Duplicate groups: {len(dup_groups)}")
    print(f"  Files that would be removed: {n_dupe_copies} "
          f"({100 * n_dupe_copies / total_files:.2f}% of folder)")

    removed_filenames = set()
    hash_lookup = {}

    dest_dir = folder / "duplicates_removed"
    if execute and not hard_delete and n_dupe_copies > 0:
        dest_dir.mkdir(exist_ok=True)

    for h, entries in groups.items():
        survivor = pick_survivor(entries)
        hash_lookup[h] = survivor["path"].name

        for e in entries:
            is_survivor = e["path"] == survivor["path"]
            action = "keep" if is_survivor else ("delete" if hard_delete else "move")

            manifest_rows.append({
                "folder": str(folder),
                "filename": e["path"].name,
                "shape": "x".join(map(str, e["shape"])),
                "valid_fraction": f"{e['valid_fraction']:.4f}",
                "content_hash": h,
                "group_size": len(entries),
                "survivor_filename": survivor["path"].name,
                "action": action if execute else f"[dry-run] {action}",
            })

            if is_survivor:
                continue

            removed_filenames.add(e["path"].name)

            if not execute:
                continue

            if hard_delete:
                e["path"].unlink()
            else:
                shutil.move(str(e["path"]), str(dest_dir / e["path"].name))

    if not execute:
        print("  [DRY RUN] No files were touched. Re-run with --execute to apply.")
    elif hard_delete:
        print(f"  Deleted {len(removed_filenames)} duplicate files permanently.")
    else:
        print(f"  Moved {len(removed_filenames)} duplicate files to: {dest_dir}")

    return removed_filenames, hash_lookup


def sync_metadata_csv(csv_path, removed_filenames, execute):
    """
    Drops rows referencing removed filenames from a copy of the given
    CSV. Matches any column whose value (as a string) equals a removed
    filename, or equals the filename's stem (in case the CSV stores
    the sample number rather than the full filename, as
    getLandsat()'s success CSV does via 'landsat_file').
    """
    csv_path = Path(csv_path)
    if not csv_path.exists():
        print(f"  WARNING: metadata CSV not found: {csv_path} -- skipping")
        return

    removed_stems = {Path(f).stem for f in removed_filenames}

    with open(csv_path, "r", newline="") as f:
        reader = csv.DictReader(f)
        fieldnames = reader.fieldnames
        rows = list(reader)

    def row_is_removed(row):
        for value in row.values():
            if value in removed_filenames or value in removed_stems:
                return True
        return False

    kept_rows = [r for r in rows if not row_is_removed(r)]
    n_dropped = len(rows) - len(kept_rows)

    out_path = csv_path.with_name(csv_path.stem + "_deduped.csv")
    print(f"\n  Metadata CSV: {csv_path}")
    print(f"    Rows total: {len(rows)}, rows dropped: {n_dropped}")

    if not execute:
        print(f"    [DRY RUN] Would write {out_path}")
        return

    with open(out_path, "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(kept_rows)
    print(f"    Wrote {out_path}")


def cross_folder_report(all_hash_lookups, dir_labels):
    """
    all_hash_lookups: list of (label, hash_lookup dict) per folder,
    AFTER within-folder dedup (so each dict has at most one survivor
    per hash for that folder).
    """
    print(f"\n{'=' * 70}")
    print("CROSS-FOLDER DUPLICATE CHECK (not auto-resolved)")
    print("=" * 70)

    hash_to_labels = defaultdict(list)
    for label, lookup in all_hash_lookups:
        for h, fname in lookup.items():
            hash_to_labels[h].append((label, fname))

    cross = {h: v for h, v in hash_to_labels.items() if len(v) > 1}

    if not cross:
        print("  None found -- no sample content appears in more than one folder.")
        return

    print(f"  Found {len(cross)} content-hashes present in more than one folder. "
          f"This usually means the SAME location ended up labeled both\n"
          f"  positive and negative -- a labeling conflict, not a simple "
          f"duplicate. Resolve manually. Examples:")
    for h, locations in list(cross.items())[:20]:
        loc_str = ", ".join(f"{label}:{fname}" for label, fname in locations)
        print(f"    {h[:10]}...: {loc_str}")
    if len(cross) > 20:
        print(f"    ... and {len(cross) - 20} more")


def main():
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument(
        "--dir", action="append", required=True, dest="dirs",
        help="Folder of .npy samples to dedupe. Repeat --dir for multiple folders "
             "(e.g. once for value, once for negative).",
    )
    parser.add_argument(
        "--metadata-csv", action="append", default=[], dest="metadata_csvs",
        help="Optional metadata CSV to keep in sync with a --dir, matched by "
             "position (1st --metadata-csv goes with 1st --dir, etc). Pass an "
             "empty string '' to skip a particular folder if only some have one.",
    )
    parser.add_argument(
        "--execute", action="store_true",
        help="Actually move/delete files and write synced CSVs. Without this "
             "flag, the script only reports what it WOULD do.",
    )
    parser.add_argument(
        "--hard-delete", action="store_true",
        help="Permanently delete duplicates instead of moving them into a "
             "duplicates_removed/ subfolder. Only takes effect with --execute.",
    )
    parser.add_argument(
        "--manifest-out", default="./dedupe_manifest.csv",
        help="Where to write the CSV manifest describing every kept/removed file.",
    )
    args = parser.parse_args()

    if args.metadata_csvs and len(args.metadata_csvs) != len(args.dirs):
        print("ERROR: if you pass --metadata-csv, pass exactly one per --dir "
              "(use '' for folders with no CSV).", file=sys.stderr)
        sys.exit(1)

    if not args.execute:
        print("Running in DRY-RUN mode. Nothing will be modified.")
        print("Re-run with --execute once you're happy with the report below.\n")

    manifest_rows = []
    all_hash_lookups = []

    for i, folder in enumerate(args.dirs):
        removed, hash_lookup = dedupe_folder(
            folder, args.execute, args.hard_delete, manifest_rows
        )
        all_hash_lookups.append((str(folder), hash_lookup))

        if args.metadata_csvs and args.metadata_csvs[i]:
            sync_metadata_csv(args.metadata_csvs[i], removed, args.execute)

    cross_folder_report(all_hash_lookups, args.dirs)

    manifest_path = Path(args.manifest_out)
    with open(manifest_path, "w", newline="") as f:
        writer = csv.DictWriter(
            f,
            fieldnames=[
                "folder", "filename", "shape", "valid_fraction",
                "content_hash", "group_size", "survivor_filename", "action",
            ],
        )
        writer.writeheader()
        writer.writerows(manifest_rows)

    print(f"\n{'=' * 70}")
    print(f"Manifest written to: {manifest_path} ({len(manifest_rows)} rows)")
    if not args.execute:
        print("This was a DRY RUN -- nothing on disk was changed.")
    print("=" * 70)


if __name__ == "__main__":
    main()
