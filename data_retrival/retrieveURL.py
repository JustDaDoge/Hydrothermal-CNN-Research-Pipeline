from hyp3_sdk import HyP3
import json

def getURL(jobname):
    username = str(input("enter your ASF user: "))
    password = str(input("enter your ASF password: "))
    hyp3 = HyP3(username=username, password=password)

    past_jobs = hyp3.find_jobs(name=jobname)
    sucessful_jobs = [job for job in past_jobs if job.succeeded()]

    print(f"ratio of sucessful jobs {len(sucessful_jobs)/len(past_jobs)}")
    print(f"Amount of sucessful jobs {len(sucessful_jobs)}")

    inSAR_download_urls = [in_SARfile['url'] for job in sucessful_jobs for in_SARfile in job.files]

    with open("asf_download_urls.txt", "w") as f:
        for url in inSAR_download_urls:
            f.write(url + "\n")

if __name__ == "__main__":
    getURL("my_inSAR_job")
