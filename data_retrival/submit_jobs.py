import json
from pathlib import Path

from hyp3_sdk import HyP3
from hyp3_sdk.util import chunk

# Configuration
INPUT_FILE = "valid_inSAR_pairs_best_per_point.json"

SUBMISSION_RECORD_FILE = "submitted_jobs.json"
FAILED_JOBS_FILE = "failed_jobs.json"
JOB_MANIFEST_FILE = "job_manifest.json"

BATCH_SIZE = 200
JOB_NAME = "new_negative_inSAR_jobs"

MAX_PERPENDICULAR_BASELINE = 150

# JSON Helpers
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
            indent=2,
        )

    temp_file.replace(filename)

# Submission
def submit(job_name, valid_inSAR_pairs):

    username = input(
        "Enter your ASF user: "
    )

    password = input(
        "Enter your ASF password: "
    )

    hyp3 = HyP3(
        username=username,
        password=password,
    )

    # Prepare unique jobs
    prepared_records = []

    seen = set()

    skipped_baseline = 0
    skipped_duplicate = 0
    preparation_failed = 0

    for pair in valid_inSAR_pairs:

        reference_scene = pair[
            "reference_scene"
        ]

        second_scene = pair[
            "second_scene"
        ]

        key = (
            reference_scene,
            second_scene,
        )

        # Deal with duplicates
        if key in seen:

            skipped_duplicate += 1

            continue

        # Perpendicular baseline filter
        perpendicular_baseline = pair.get(
            "perpendicular_baseline"
        )

        if perpendicular_baseline is None:

            skipped_baseline += 1

            print(
                f"Skipping pair with missing "
                f"perpendicular baseline: {key}"
            )

            continue

        if (abs(perpendicular_baseline) > MAX_PERPENDICULAR_BASELINE):

            skipped_baseline += 1
            continue

        seen.add(key)

        # Prepare HyP3 job
        try:

            prepared_job = (
                hyp3.prepare_insar_isce_burst_job(
                    granule1=reference_scene,
                    granule2=second_scene,
                    name=job_name,
                )
            )

            metadata = {
                "reference_scene": (
                    reference_scene
                ),

                "second_scene": (
                    second_scene
                ),

                "points": list(
                    pair.get(
                        "points",
                        []
                    )
                ),

                "polarization": pair.get(
                    "polarization"
                ),

                "days_apart": pair.get(
                    "days_apart"
                ),

                "temporal_baseline": (
                    pair.get(
                        "temporal_baseline"
                    )
                ),

                "perpendicular_baseline": (
                    perpendicular_baseline
                ),

                "direction": pair.get(
                    "direction"
                ),
            }

            prepared_records.append(
                {
                    "job": prepared_job,
                    "metadata": metadata,
                }
            )

        except Exception as e:

            preparation_failed += 1

            print(
                f"Error when preparing job "
                f"{key}: {e}"
            )

    # Summary
    print(
        f"\nPrepared "
        f"{len(prepared_records):,} "
        f"unique HyP3 jobs."
    )

    print(
        f"Skipped duplicates: "
        f"{skipped_duplicate:,}"
    )

    print(
        f"Skipped baseline/missing baseline: "
        f"{skipped_baseline:,}"
    )

    print(
        f"Preparation failures: "
        f"{preparation_failed:,}"
    )

    # Save preparation manifest
    pair_metadata = [
        record["metadata"]
        for record in prepared_records
    ]

    save_json(
        pair_metadata,
        JOB_MANIFEST_FILE,
    )

    print(
        f"Job preparation manifest saved to "
        f"{JOB_MANIFEST_FILE}"
    )

    # Submit batches
    submitted_records = []
    failed_records = []

    for chunk_number, record_chunk in enumerate(
        chunk(prepared_records, BATCH_SIZE),
        start=1,
    ):

        job_chunk = [
            record["job"]
            for record in record_chunk
        ]

        metadata_chunk = [
            record["metadata"]
            for record in record_chunk
        ]

        print(
            f"\nSubmitting batch "
            f"{chunk_number} "
            f"({len(job_chunk)} jobs)..."
        )

        try:

            submitted_chunk = (
                hyp3.submit_prepared_jobs(
                    job_chunk
                )
            )

            if len(submitted_chunk) != len(metadata_chunk):

                raise RuntimeError(
                    "HyP3 returned a different "
                    "number of jobs than were "
                    "submitted in the batch."
                )

            # Associate submitted jobs with metadata
            for submitted_job, metadata in zip(
                submitted_chunk,
                metadata_chunk,
            ):

                submitted_records.append(
                    {
                        "job_id": (
                            submitted_job.job_id
                        ),

                        "name": job_name,

                        "status": "submitted",

                        "reference_scene": (
                            metadata[
                                "reference_scene"
                            ]
                        ),

                        "second_scene": (
                            metadata[
                                "second_scene"
                            ]
                        ),

                        "points": metadata[
                            "points"
                        ],

                        "polarization": (
                            metadata[
                                "polarization"
                            ]
                        ),

                        "days_apart": (
                            metadata[
                                "days_apart"
                            ]
                        ),

                        "temporal_baseline": (
                            metadata[
                                "temporal_baseline"
                            ]
                        ),

                        "perpendicular_baseline": (
                            metadata[
                                "perpendicular_baseline"
                            ]
                        ),

                        "direction": (
                            metadata[
                                "direction"
                            ]
                        ),
                    }
                )

            print(
                f"Successfully submitted "
                f"{len(submitted_chunk)} jobs."
            )

        except Exception as e:

            print(
                f"\nBatch {chunk_number} "
                f"failed: {e}"
            )

            print("Retrying jobs individually...")

            # Individual retry
            for job, metadata in zip(
                job_chunk,
                metadata_chunk,
            ):

                try:

                    submitted = (
                        hyp3.submit_prepared_jobs(
                            [job]
                        )
                    )

                    if len(submitted) != 1:

                        raise RuntimeError(
                            "Expected exactly one "
                            "submitted job."
                        )

                    submitted_job = (
                        submitted[0]
                    )

                    submitted_records.append(
                        {
                            "job_id": (
                                submitted_job.job_id
                            ),

                            "name": job_name,

                            "status": "submitted",

                            "reference_scene": (
                                metadata[
                                    "reference_scene"
                                ]
                            ),

                            "second_scene": (
                                metadata[
                                    "second_scene"
                                ]
                            ),

                            "points": metadata[
                                "points"
                            ],

                            "polarization": (
                                metadata[
                                    "polarization"
                                ]
                            ),

                            "days_apart": (
                                metadata[
                                    "days_apart"
                                ]
                            ),

                            "temporal_baseline": (
                                metadata[
                                    "temporal_baseline"
                                ]
                            ),

                            "perpendicular_baseline": (
                                metadata[
                                    "perpendicular_baseline"
                                ]
                            ),

                            "direction": (
                                metadata[
                                    "direction"
                                ]
                            ),
                        }
                    )

                    print(
                        "Individual job "
                        "submitted successfully."
                    )

                except Exception as single_error:

                    failed_records.append(
                        {
                            "reference_scene": (
                                metadata[
                                    "reference_scene"
                                ]
                            ),

                            "second_scene": (
                                metadata[
                                    "second_scene"
                                ]
                            ),

                            "points": metadata[
                                "points"
                            ],

                            "error": str(
                                single_error
                            ),
                        }
                    )

                    print(
                        "  Individual job "
                        "failed."
                    )

    # Save results
    save_json(
        submitted_records,
        SUBMISSION_RECORD_FILE,
    )

    save_json(
        failed_records,
        FAILED_JOBS_FILE,
    )

    # Job ID text file
    with open("submitted_job_ids.txt","w") as f:
        for record in submitted_records:

            f.write(
                record["job_id"]
                + "\n"
            )

    # Final summary
    print("\n==========================================")

    print("SUBMISSION COMPLETE")

    print(
        f"Successfully submitted: "
        f"{len(submitted_records):,}"
    )

    print(
        f"Failed submissions: "
        f"{len(failed_records):,}"
    )

    print(
        f"Job manifest: "
        f"{JOB_MANIFEST_FILE}"
    )

    print(
        f"Submission records: "
        f"{SUBMISSION_RECORD_FILE}"
    )

    print("==========================================")

    return submitted_records

# Main
if __name__ == "__main__":

    with open(INPUT_FILE,"r") as f:
        valid_inSAR_pairs = json.load(f)

    submit(
        JOB_NAME,
        valid_inSAR_pairs,
    )
