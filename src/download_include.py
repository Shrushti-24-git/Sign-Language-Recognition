
import json
import urllib.request
from remotezip import RemoteZip
import pandas as pd

BASE_URL = "https://zenodo.org/api/records/4010759"

# Load INCLUDE-50 video paths from all three splits
wanted = set()

for split in ["train", "val", "test"]:
    df = pd.read_parquet(f"dataset/metadata/{split}.parquet")
    subset = df[df["include_50"] == True]
    wanted.update(subset["video_path"].dropna().tolist())

print(f"Unique required videos: {len(wanted)}")

# Fetch Zenodo file information
print("\nFetching Zenodo file list...")
with urllib.request.urlopen(BASE_URL) as response:
    record = json.load(response)

# Identify ZIP categories needed
categories = {path.split("/")[0] for path in wanted}

zip_files = [
    f for f in record["files"]
    if f["key"].endswith(".zip")
    and any(f["key"].startswith(category + "_") for category in categories)
]

print(f"Relevant ZIP parts to scan: {len(zip_files)}")

# Scan ZIP indexes remotely
matches = {}
failed = []

for index, file in enumerate(zip_files, 1):
    name = file["key"]
    url = file["links"]["self"]

    print(f"\n[{index}/{len(zip_files)}] Scanning {name}...")

    try:
        with RemoteZip(url) as archive:
            for info in archive.infolist():
                path = info.filename.lstrip("./")

                if path in wanted:
                    matches[path] = {
                        "zip": name,
                        "size": info.file_size
                    }

    except Exception as error:
        failed.append((name, str(error)))
        print("Could not scan:", error)

# Display results
total_bytes = sum(item["size"] for item in matches.values())

print("\n========== SCAN RESULTS ==========")
print("Required videos:", len(wanted))
print("Videos located:", len(matches))
print(f"Estimated video size: {total_bytes / (1024**3):.2f} GB")

print("\nRequired ZIP parts:")
used_zips = sorted({item["zip"] for item in matches.values()})

for name in used_zips:
    count = sum(1 for item in matches.values() if item["zip"] == name)
    print(f"{name}: {count} videos")

missing = wanted - set(matches)

print("\nMissing videos:", len(missing))
if missing:
    for path in sorted(missing):
        print("MISSING:", path)

if failed:
    print("\nZIP scan failures:")
    for name, error in failed:
        print(name, error)

# Save mapping for the download step
with open("dataset/metadata/include50_mapping.json", "w") as f:
    json.dump(matches, f, indent=2)

print("\nMapping saved to dataset/metadata/include50_mapping.json")
