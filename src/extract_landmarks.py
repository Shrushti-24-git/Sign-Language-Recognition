
import cv2
import json
import numpy as np
import pandas as pd
import mediapipe as mp

from pathlib import Path

# ==============================
# PROJECT SETTINGS
# ==============================

METADATA_DIR = Path("dataset/metadata")
RAW_DIR = Path("dataset/raw")
OUTPUT_DIR = Path("dataset/processed")

SEQUENCE_LENGTH = 30
MAX_HANDS = 2

# False = Process all remaining videos
TEST_MODE = False

mp_hands = mp.solutions.hands


# ==============================
# LANDMARK EXTRACTION FUNCTION
# ==============================

def extract_video(video_path):

    cap = cv2.VideoCapture(str(video_path))

    if not cap.isOpened():
        print("Could not open:", video_path)
        return None

    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))

    if total_frames <= 0:
        cap.release()
        return None

    # Select 30 equally spaced frames
    indices = np.linspace(
        0,
        total_frames - 1,
        SEQUENCE_LENGTH
    ).astype(int)

    selected_frames = []

    for index in indices:

        cap.set(cv2.CAP_PROP_POS_FRAMES, int(index))

        ret, frame = cap.read()

        if not ret:
            cap.release()
            return None

        selected_frames.append(frame)

    cap.release()

    sequence = []

    with mp_hands.Hands(
        static_image_mode=True,
        max_num_hands=MAX_HANDS,
        min_detection_confidence=0.5
    ) as hands:

        for frame in selected_frames:

            rgb = cv2.cvtColor(
                frame,
                cv2.COLOR_BGR2RGB
            )

            results = hands.process(rgb)

            # 2 hands x 21 landmarks x 3 coordinates
            frame_data = np.zeros(126, dtype=np.float32)

            hand_data = {}

            if results.multi_hand_landmarks:

                if results.multi_handedness:

                    for landmarks, handedness in zip(
                        results.multi_hand_landmarks,
                        results.multi_handedness
                    ):

                        side = handedness.classification[0].label

                        coords = []

                        for point in landmarks.landmark:

                            coords.extend([
                                point.x,
                                point.y,
                                point.z
                            ])

                        hand_data[side] = coords

            if "Left" in hand_data:
                frame_data[:63] = hand_data["Left"]

            if "Right" in hand_data:
                frame_data[63:] = hand_data["Right"]

            sequence.append(frame_data)

    return np.array(sequence, dtype=np.float32)


# ==============================
# MAIN FUNCTION
# ==============================

def main():

    print("\nLoading dataset metadata...")

    splits = {
        "train": pd.read_parquet(
            METADATA_DIR / "train.parquet"
        ),

        "val": pd.read_parquet(
            METADATA_DIR / "val.parquet"
        ),

        "test": pd.read_parquet(
            METADATA_DIR / "test.parquet"
        )
    }

    with open(
        METADATA_DIR / "include50_mapping.json",
        "r"
    ) as f:

        mapping = json.load(f)

    seen_videos = set()
    tasks = []

    # Preserve split order: train -> val -> test
    for split_name, df in splits.items():

        df = df[df["include_50"] == True]

        for _, row in df.iterrows():

            video_path = row["video_path"]

            if video_path not in mapping:
                continue

            if video_path in seen_videos:
                continue

            seen_videos.add(video_path)

            tasks.append((
                split_name,
                video_path,
                row["label"]
            ))

    print("Total unique videos:", len(tasks))

    if TEST_MODE:

        tasks = tasks[:1]

        print("TEST MODE: Processing one video")

    # ==============================
    # PROCESS VIDEOS
    # ==============================

    successful = 0
    failed = 0
    skipped = 0

    for index, (split_name, video_path, label) in enumerate(
        tasks,
        1
    ):

        source = RAW_DIR / video_path

        output_file = (
            OUTPUT_DIR
            / split_name
            / Path(video_path).with_suffix(".npy")
        )

        output_file.parent.mkdir(
            parents=True,
            exist_ok=True
        )

        # Skip only if existing file has correct shape
        if output_file.exists():

            try:
                existing_data = np.load(output_file)

                if existing_data.shape == (
                    SEQUENCE_LENGTH,
                    126
                ):

                    print(
                        f"[{index}/{len(tasks)}] Already processed:",
                        video_path
                    )

                    successful += 1
                    skipped += 1
                    continue

            except Exception:
                print("Existing file invalid. Reprocessing:", video_path)

        print(
            f"\n[{index}/{len(tasks)}] Processing:",
            video_path
        )

        try:

            landmarks = extract_video(source)

            if landmarks is None:

                print("Failed:", video_path)
                failed += 1
                continue

            if landmarks.shape != (SEQUENCE_LENGTH, 126):

                print("Incorrect shape:", video_path)
                failed += 1
                continue

            np.save(output_file, landmarks)

            successful += 1

            print("Label:", label)
            print("Shape:", landmarks.shape)
            print("Saved:", output_file)

        except Exception as e:

            print("Error:", video_path)
            print("Reason:", e)

            failed += 1

    # ==============================
    # FINAL SUMMARY
    # ==============================

    print("\n========== EXTRACTION SUMMARY ==========")

    print("Total videos:", len(tasks))
    print("Successful:", successful)
    print("Skipped existing:", skipped)
    print("Failed:", failed)

    print("\nLandmark extraction run completed!")


if __name__ == "__main__":
    main()
