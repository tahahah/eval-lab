# /// script
# requires-python = ">=3.12,<3.13"
# dependencies = ["lightning-sdk==2026.12.10"]
# ///

import argparse
from uuid import uuid4

from lightning_sdk import Job, Machine, Studio


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("teamspace")
    parser.add_argument("studio")
    args = parser.parse_args()

    name = f"eval-lab-{uuid4().hex[:12]}"
    studio = Studio(args.studio, teamspace=args.teamspace)
    studio.upload_file("dist/gpu.py", f"{name}.py")
    job = Job.run(
        name=name,
        studio=studio,
        machine=Machine.T4,
        command=f"timeout 1100 python {name}.py",
        reuse_snapshot=False,
        max_run_attempts=1,
    )
    print(f"{name}: {job.link}")
    print(f"Inspect logs: /teamspace/jobs/{name}/logs")


if __name__ == "__main__":
    main()
