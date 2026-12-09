
import json
import shutil
import time
import urllib.request
from pathlib import Path
from collections import defaultdict

from remotezip import RemoteZip

API_URL = "https://zenodo.org/api/records/4010759"

MAPPING_FILE = Path("dataset/metadata/include50_mapping.json")
OUTPUT_DIR = Path("dataset/raw")

with open(MAPPING_FILE, "r") as f:
    mapping = json.load(f)

print("Fetching Zenodo file information...")
with urllib.request.urlopen(API_URL) as response:
    record = json.load(response)

file_info = {item["key"]: item for item in record["files"]}

grouped = defaultdict(list)

for video_path, info in mapping.items():
    grouped[info["zip"]].append((video_path, info["size"]))

total = len(mapping)
completed = 0
failed = []

print(f"\nTotal videos to download: {total}")
print(f"ZIP files required: {len(grouped)}\n")

for zip_index, (zip_name, entries) in enumerate(grouped.items(), 1):

    print(f"\n[{zip_index}/{len(grouped)}] Processing {zip_name}")

    url = file_info[zip_name]["links"]["self"]

    success = False

    for attempt in range(1, 4):
        try:
            with RemoteZip(url) as archive:

                member_lookup = {
                    item.filename.lstrip("./"): item.filename
                    for item in archive.infolist()
                }

                for video_path, expected_size in entries:

                    output_path = OUTPUT_DIR / video_path

                    if (
                        output_path.exists()
                        and output_path.stat().st_size == expected_size
                    ):
                        completed += 1
                        continue

                    member_name = member_lookup.get(video_path)

                    if member_name is None:
                        raise FileNotFoundError(video_path)

                    output_path.parent.mkdir(
                        parents=True, exist_ok=True
                    )

                    temp_path = output_path.with_suffix(
                        output_path.suffix + ".part"
                    )

                    with archive.open(member_name) as source:
                        with open(temp_path, "wb") as destination:
                            shutil.copyfileobj(
                                source, destination, 1024 * 1024
                            )

                    if temp_path.stat().st_size != expected_size:
                        temp_path.unlink(missing_ok=True)
                        raise ValueError(
                            f"Size mismatch: {video_path}"
                        )

                    temp_path.replace(output_path)
                    completed += 1

                    print(
                        f"Downloaded {completed}/{total}: {video_path}"
                    )

            success = True
            break

        except Exception as error:
            print(f"Attempt {attempt} failed: {error}")
            time.sleep(3)

    if not success:
        failed.append(zip_name)
        print(f"Could not process: {zip_name}")

print("\n========== DOWNLOAD SUMMARY ==========")
print(f"Completed: {completed}/{total}")
print(f"Failed ZIP files: {failed}")

if not failed:
    print("All INCLUDE-50 videos downloaded successfully!")
