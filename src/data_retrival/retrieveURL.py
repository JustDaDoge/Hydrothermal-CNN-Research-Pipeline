import json
from pathlib import Path

from hyp3_sdk import HyP3

# Configuration
SUBMITTED_FILE = "submitted_jobs.json"

OUTPUT_FILE = "completed_products.json"

URL_TEXT_FILE = "asf_download_urls.txt"

JOB_NAME = "new_negative_inSAR_jobs"

# JSON Helpers
def save_json(data, filename):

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

# Load submitted products/jobs
def load_submitted_jobs():

    with open(SUBMITTED_FILE, "r") as f:
        records = json.load(f)

    return {
        record["job_id"]: record
        for record in records
    }

# Retrieve products
def getURL(jobname):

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

    # Load exact job → metadata mapping
    submitted_jobs = (
        load_submitted_jobs()
    )

    print(
        f"Loaded "
        f"{len(submitted_jobs):,} "
        f"submitted jobs."
    )

    # Query HyP3
    past_jobs = hyp3.find_jobs(
        name=jobname
    )

    if not past_jobs:

        print("No HyP3 jobs found.")
        return []

    print(
        f"Total HyP3 jobs found: "
        f"{len(past_jobs):,}"
    )

    # Successful jobs
    successful_jobs = [
        job
        for job in past_jobs
        if job.succeeded()
    ]

    print(
        f"Successful jobs: "
        f"{len(successful_jobs):,}"
    )

    print(
        f"Not successful yet: "
        f"{len(past_jobs) - len(successful_jobs):,}"
    )

    # Extract ZIP products
    completed_products = []

    download_urls = []

    unmatched_jobs = []

    for job in successful_jobs:

        metadata = submitted_jobs.get(
            job.job_id
        )

        if metadata is None:

            unmatched_jobs.append(
                job.job_id
            )

            print(
                f"WARNING: job "
                f"{job.job_id} "
                f"was not found in "
                f"{SUBMITTED_FILE}"
            )

            continue

        # Find HyP3 ZIP
        zip_found = False

        for product_file in job.files:

            url = product_file.get(
                "url"
            )

            if not url:
                continue

            filename = product_file.get(
                "filename",
                ""
            )

            url_without_query = (
                url.split("?")[0]
            )

            is_zip = (
                filename.lower().endswith(
                    ".zip"
                )
                or url_without_query.lower().endswith(
                    ".zip"
                )
            )

            if not is_zip:
                continue

            # Create process_data.py input record
            record = {
                "job_id": job.job_id,

                "url": url,

                "filename": filename,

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

                "points": metadata.get(
                    "points",
                    []
                ),

                "polarization": metadata.get(
                    "polarization"
                ),

                "days_apart": metadata.get(
                    "days_apart"
                ),

                "temporal_baseline": (
                    metadata.get(
                        "temporal_baseline"
                    )
                ),

                "perpendicular_baseline": (
                    metadata.get(
                        "perpendicular_baseline"
                    )
                ),

                "direction": metadata.get(
                    "direction"
                ),
            }

            completed_products.append(
                record
            )

            download_urls.append(
                url
            )

            zip_found = True

            # One ZIP is sufficient.
            break

        if not zip_found:

            print(
                f"WARNING: successful job "
                f"{job.job_id} has no ZIP file."
            )

    # Save structured output
    save_json(
        completed_products,
        OUTPUT_FILE,
    )

    # Save URL-only file
    with open(URL_TEXT_FILE, "w") as f:

        for url in download_urls:
            f.write(
                url + "\n"
            )

    # Summary
    print("\n==========================================")

    print(
        "PRODUCT RETRIEVAL COMPLETE"
    )

    print(
        f"Successful products: "
        f"{len(completed_products):,}"
    )

    print(
        f"Unmatched jobs: "
        f"{len(unmatched_jobs):,}"
    )

    print(
        f"Structured output: "
        f"{OUTPUT_FILE}"
    )

    print(
        f"URL list: "
        f"{URL_TEXT_FILE}"
    )

    print("==========================================")

    if unmatched_jobs:

        print("\nWARNING:")

        print(
            "Some successful HyP3 jobs were not "
            "present in submitted_jobs.json."
        )

    return completed_products

# main
if __name__ == "__main__":

    getURL(
        JOB_NAME
    )
