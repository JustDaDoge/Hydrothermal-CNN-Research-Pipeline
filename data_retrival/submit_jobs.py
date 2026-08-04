import json
from hyp3_sdk import HyP3, Batch
from hyp3_sdk.util import chunk
import requests

def submit(job_name, valid_inSAR_pairs):
    #login
    username = str(input("enter your ASF user: "))
    password = str(input("enter your ASF password: "))
    hyp3 = HyP3(username=username, password=password)

    #creating prepared jobs
    jobs_list = []
    for pair in valid_inSAR_pairs:
        inSAR_job = hyp3.prepare_insar_isce_burst_job(
            granule1=pair['reference_scene'],
            granule2=pair['second_scene'],
            name=job_name
        )
        jobs_list.append(inSAR_job)

    print(f"Prepared {len(jobs_list)} individual burst jobs.")

    submitted_batch = Batch()

    failed_jobs = []

    for chunk_num, job_chunk in enumerate(chunk(jobs_list, 200)):

        try:
            print(f"Submitting chunk {chunk_num}")

            submitted_chunk = hyp3.submit_prepared_jobs(job_chunk)

            submitted_batch += submitted_chunk

        except Exception as e:
            print(f"Chunk {chunk_num} failed")

            if hasattr(e, "response"):
                print("Status:", e.response.status_code)
                print("Response:", e.response.text)

            print("finding individual jobs")

            # Find the bad job
            for job in job_chunk:
                try:
                    submitted_batch += hyp3.submit_prepared_jobs([job])

                    print("one job submitted")
                except Exception as single_error:
                    print("\nBad job found:")

                    failed_jobs.append(job)

                    if hasattr(single_error, "response"):
                        print(single_error.response.text)

                    continue
    with open("submitted_job_ids.txt", "w") as f:
        for job in submitted_batch:
            f.write(job.job_id + "\n")

    print(f"Successfully submitted a total of {len(submitted_batch)} jobs!")
    print(f"Number of failed jobs: {len(failed_jobs)}")

if __name__ == "__main__":
    with open("valid_inSAR_pairs.json", "r") as file:
        valid_inSAR_pairs = json.load(file)

    submit("inSAR_jobs", valid_inSAR_pairs)
