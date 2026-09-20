import argparse
import os
import csv
import cv2
import numpy as np
import math

EXCLUDED_LANDMARK_IDS = []

LANDMARK_MAGNITUDE_FIELDNAMES = ["sample_path", "emotion"]
for i in range(468):
    if i in EXCLUDED_LANDMARK_IDS:
        continue
    LANDMARK_MAGNITUDE_FIELDNAMES.extend([
        f"landmark_{i}_dx",
        f"landmark_{i}_dy",
        f"landmark_{i}_magnitude",
    ])

REGION_FLOW_FIELDNAMES = [
    "sample_path",
    "emotion",
    "region_eyebrow_dx_left_minus_right",
    "region_cheek_dx_left_minus_right",
    "region_mouth_corner_dx_left_minus_right",
    "region_right_eyebrow_dy_inner_minus_outer",
    "region_left_eyebrow_dy_inner_minus_outer",
    "region_right_eyebrow_dy",
    "region_left_eyebrow_dy",
    "region_right_cheek_dy",
    "region_left_cheek_dy",
    "region_right_mouth_corner_dy",
    "region_left_mouth_corner_dy",
    "region_chin_dy",
]


def get_sample_path_and_emotion(sample_dir, base_folder):
    rel_dir = os.path.relpath(str(sample_dir), str(base_folder))
    parts = rel_dir.split(os.sep)
    emotion = parts[0] if parts and parts[0] != "." else ""
    sample_path = "/".join(parts[1:]) if len(parts) > 1 else rel_dir.replace(os.sep, "/")
    return sample_path, emotion


def build_landmark_magnitude_row(sample_path, emotion, landmarks, flow_map, magnitude_map, width, height):
    row = {
        "sample_path": sample_path,
        "emotion": emotion,
    }
    for i in range(468):
        if i in EXCLUDED_LANDMARK_IDS:
            continue
        x = int(landmarks[i].x * width)
        y = int(landmarks[i].y * height)
        x = min(max(x, 0), width - 1)
        y = min(max(y, 0), height - 1)
        row[f"landmark_{i}_dx"] = f"{float(flow_map[y, x, 0]):.4f}"
        row[f"landmark_{i}_dy"] = f"{float(flow_map[y, x, 1]):.4f}"
        row[f"landmark_{i}_magnitude"] = f"{float(magnitude_map[y, x]):.4f}"
    return row


def format_decimal(value):
    return f"{float(value):.4f}"


def clamp_box(x1, y1, x2, y2, width, height):
    return (
        max(0, min(int(x1), width - 1)),
        max(0, min(int(y1), height - 1)),
        max(0, min(int(x2), width)),
        max(0, min(int(y2), height)),
    )


def get_bounding_box(landmarks, points_indices, width, height, pad=5):
    pts = [landmarks[i] for i in points_indices]
    xs = [p.x * width for p in pts]
    ys = [p.y * height for p in pts]
    return clamp_box(min(xs) - pad, min(ys) - pad, max(xs) + pad, max(ys) + pad, width, height)


def get_point_box(landmarks, idx, width, height, size=10):
    p = landmarks[idx]
    x, y = int(p.x * width), int(p.y * height)
    r = size // 2
    return clamp_box(x - r, y - r, x + r, y + r, width, height)


def build_region_rois(landmarks, width, height):
    return {
        "right_eyebrow": get_bounding_box(landmarks, [336, 296, 334, 293, 300], width, height, pad=4),
        "left_eyebrow": get_bounding_box(landmarks, [107, 66, 105, 63, 70], width, height, pad=4),
        "right_inner_eyebrow": get_bounding_box(landmarks, [336, 285], width, height, pad=4),
        "left_inner_eyebrow": get_bounding_box(landmarks, [107, 55], width, height, pad=4),
        "right_outer_eyebrow": get_bounding_box(landmarks, [293, 283], width, height, pad=4),
        "left_outer_eyebrow": get_bounding_box(landmarks, [63, 53], width, height, pad=4),
        "right_cheek": get_point_box(landmarks, 330, width, height, size=8),
        "left_cheek": get_point_box(landmarks, 101, width, height, size=8),
        "right_mouth_corner": get_point_box(landmarks, 291, width, height, size=8),
        "left_mouth_corner": get_point_box(landmarks, 61, width, height, size=8),
        "chin": get_point_box(landmarks, 199, width, height, size=8),
    }

def weighted_region_vector(flow_map, box):
    x1, y1, x2, y2 = box
    roi = flow_map[y1:y2, x1:x2]
    if roi.size == 0:
        return 0.0, 0.0

    mag, _ = cv2.cartToPolar(roi[..., 0], roi[..., 1])
    max_mag = float(np.max(mag))
    if max_mag <= 1e-6:
        return float(np.mean(roi[..., 0])), float(np.mean(roi[..., 1]))

    weights = np.clip(mag / (max_mag + 1e-6), 0, 1)
    avg_dx = float(np.mean(roi[..., 0] * weights))
    avg_dy = float(np.mean(roi[..., 1] * weights)) * -1.0
    return avg_dx, avg_dy



def build_region_flow_row(sample_path, emotion, landmarks, flow_map, width, height):
    rois = build_region_rois(landmarks, width, height)
    vectors = {
        name: weighted_region_vector(flow_map, box)
        for name, box in rois.items()
    }

    def dx(name):
        return vectors[name][0]

    def dy(name):
        return vectors[name][1]

    return {
        "sample_path": sample_path,
        "emotion": emotion,
        "region_eyebrow_dx_left_minus_right": format_decimal(dx("left_eyebrow") - dx("right_eyebrow")),
        "region_cheek_dx_left_minus_right": format_decimal(dx("left_cheek") - dx("right_cheek")),
        "region_mouth_corner_dx_left_minus_right": format_decimal(dx("left_mouth_corner") - dx("right_mouth_corner")),
        "region_right_eyebrow_dy_inner_minus_outer": format_decimal(
            dy("right_inner_eyebrow") - dy("right_outer_eyebrow")
        ),
        "region_left_eyebrow_dy_inner_minus_outer": format_decimal(
            dy("left_inner_eyebrow") - dy("left_outer_eyebrow")
        ),
        "region_right_eyebrow_dy": format_decimal(dy("right_eyebrow")),
        "region_left_eyebrow_dy": format_decimal(dy("left_eyebrow")),
        "region_right_cheek_dy": format_decimal(dy("right_cheek")),
        "region_left_cheek_dy": format_decimal(dy("left_cheek")),
        "region_right_mouth_corner_dy": format_decimal(dy("right_mouth_corner")),
        "region_left_mouth_corner_dy": format_decimal(dy("left_mouth_corner")),
        "region_chin_dy": format_decimal(dy("chin")),
    }

def visualize_flow_color(flow_x, flow_y, ref_image, ref_image2,
                         output_filename=None, output_path=None,
                         landmark_csv_writer=None,
                         region_csv_writer=None,
                         sample_path=None,
                         emotion=None):
    import mediapipe as mp

    h, w = flow_x.shape
    flow = np.stack([flow_x, flow_y], axis=-1)

    mp_face_mesh = mp.solutions.face_mesh
    with mp_face_mesh.FaceMesh(static_image_mode=True, max_num_faces=1, refine_landmarks=True) as face_mesh:
        results = face_mesh.process(cv2.cvtColor(ref_image, cv2.COLOR_BGR2RGB))

        if not results.multi_face_landmarks:
            print(f"[WARN] File {output_filename}: no face detected, skip.")
            return None
            
        landmarks = results.multi_face_landmarks[0].landmark
        
    corrected_flow = flow

    mag, ang = cv2.cartToPolar(corrected_flow[..., 0], corrected_flow[..., 1])
    base, _ = os.path.splitext(output_path)

    raw_uv_path = base + "_raw_uv.npz"
    os.makedirs(os.path.dirname(raw_uv_path), exist_ok=True)
    np.savez_compressed(
        raw_uv_path,
        raw_u=flow[..., 0],
        raw_v=flow[..., 1],
        corrected_u=corrected_flow[..., 0],
        corrected_v=corrected_flow[..., 1],
    )

    if landmark_csv_writer is not None and sample_path is not None and emotion is not None:
        landmark_csv_writer.writerow(
            build_landmark_magnitude_row(sample_path, emotion, landmarks, corrected_flow, mag, w, h)
        )
    if region_csv_writer is not None and sample_path is not None and emotion is not None:
        region_csv_writer.writerow(
            build_region_flow_row(sample_path, emotion, landmarks, corrected_flow, w, h)
        )
    hsv = np.zeros((h, w, 3), dtype=np.uint8)
    hsv[..., 0] = (ang * 180 / np.pi / 2).astype(np.uint8)
    hsv[..., 1] = 255
    hsv[..., 2] = cv2.normalize(mag, None, 0, 255, cv2.NORM_MINMAX).astype(np.uint8)
    bgr = cv2.cvtColor(hsv, cv2.COLOR_HSV2BGR)

    output_file_jpg = base + ".jpg"
    os.makedirs(os.path.dirname(output_file_jpg), exist_ok=True)
    cv2.imwrite(output_file_jpg, bgr)
    
    print(f"[OK] Saved optical flow image: {output_file_jpg}")
    print(f"[OK] Saved raw UV flow: {raw_uv_path}")
    return bgr

def extract_tvl1_flow(image1, image2):
    if image1.shape[:2] != image2.shape[:2]:
        image2 = cv2.resize(image2, (image1.shape[1], image1.shape[0]))

    if len(image1.shape) == 3 and image1.shape[2] == 3:
        gray1 = cv2.cvtColor(image1, cv2.COLOR_BGR2GRAY)
    else:
        gray1 = image1

    if len(image2.shape) == 3 and image2.shape[2] == 3:
        gray2 = cv2.cvtColor(image2, cv2.COLOR_BGR2GRAY)
    else:
        gray2 = image2

    tvl1 = cv2.optflow.DualTVL1OpticalFlow_create()
    flow = tvl1.calc(gray1, gray2, None)
    flow_x = flow[..., 0]
    flow_y = flow[..., 1]
    return flow_x, flow_y

def find_frame_by_suffix(sample_dir, suffix):
    matches = [
        path
        for path in sample_dir.iterdir()
        if path.is_file()
        and path.suffix.lower() == ".jpg"
        and path.stem.lower().endswith(suffix)
    ]
    return sorted(matches)[0] if matches else None


def get_flow_output_path(sample_dir, first_frame_path):
    stem = first_frame_path.stem
    if stem.lower().endswith("_first"):
        stem = stem[:-len("_first")]
    return sample_dir / f"{stem}.jpg"


def process_sample_folder(sample_dir, skip_existing=False, base_folder=None,
                          landmark_csv_writer=None, region_csv_writer=None):
    first_frame = find_frame_by_suffix(sample_dir, "_first")
    high_frame = find_frame_by_suffix(sample_dir, "_high")

    if first_frame is None or high_frame is None:
        return "missing"

    output_path = get_flow_output_path(sample_dir, first_frame)
    if skip_existing and output_path.exists():
        return "skipped"

    img_first = cv2.imread(str(first_frame))
    img_high = cv2.imread(str(high_frame))
    if img_first is None or img_high is None:
        print(f"[ERROR] Cannot read first/high frame in {sample_dir}")
        return "failed"

    flow_x, flow_y = extract_tvl1_flow(img_first, img_high)
    if flow_x is None or flow_y is None:
        print(f"[ERROR] Flow computation failed in {sample_dir}")
        return "failed"

    output_filename = output_path.stem
    sample_path = None
    emotion = None
    if base_folder is not None:
        sample_path, emotion = get_sample_path_and_emotion(sample_dir, base_folder)
    result = visualize_flow_color(
        flow_x,
        flow_y,
        ref_image=img_first,
        ref_image2=img_high,
        output_filename=output_filename,
        output_path=str(output_path),
        landmark_csv_writer=landmark_csv_writer,
        region_csv_writer=region_csv_writer,
        sample_path=sample_path,
        emotion=emotion,
    )
    return "processed" if result is not None else "failed"


def process_casme2_base_v1(base_folder, skip_existing=False, limit=None):
    from pathlib import Path

    base_path = Path(base_folder).resolve()
    if not base_path.is_dir():
        raise FileNotFoundError(f"Base folder does not exist: {base_path}")

    sample_dirs = [
        path
        for path in sorted(base_path.rglob("*"))
        if path.is_dir()
        and find_frame_by_suffix(path, "_first") is not None
        and find_frame_by_suffix(path, "_high") is not None
    ]

    if limit is not None:
        sample_dirs = sample_dirs[:limit]

    counts = {"processed": 0, "skipped": 0, "failed": 0, "missing": 0}
    total = len(sample_dirs)
    print(f"Found {total} sample folders in {base_path}")

    landmark_csv_path = base_path / ""
    region_csv_path = base_path / ""
    with landmark_csv_path.open("w", newline="", encoding="utf-8-sig") as landmark_csv_file, \
            region_csv_path.open("w", newline="", encoding="utf-8-sig") as region_csv_file:
        landmark_csv_writer = csv.DictWriter(landmark_csv_file, fieldnames=LANDMARK_MAGNITUDE_FIELDNAMES)
        region_csv_writer = csv.DictWriter(region_csv_file, fieldnames=REGION_FLOW_FIELDNAMES)
        landmark_csv_writer.writeheader()
        region_csv_writer.writeheader()
        for index, sample_dir in enumerate(sample_dirs, start=1):
            print(f"[{index}/{total}] {sample_dir}")
            status = process_sample_folder(
                sample_dir,
                skip_existing=skip_existing,
                base_folder=base_path,
                landmark_csv_writer=landmark_csv_writer,
                region_csv_writer=region_csv_writer,
            )
            counts[status] = counts.get(status, 0) + 1
    print(f"Saved MediaPipe 468 landmark flow magnitude CSV: {landmark_csv_path}")
    print(f"Saved region dx/dy CSV from corrected UV flow: {region_csv_path}")

    print(
        "Done. "
        f"processed={counts.get('processed', 0)}, "
        f"skipped={counts.get('skipped', 0)}, "
        f"failed={counts.get('failed', 0)}"
    )
    return counts


def parse_args():
    from pathlib import Path

    script_dir = Path(__file__).resolve().parent
    default_base = script_dir / ""

    parser = argparse.ArgumentParser(
        description="Compute optical flow images from *_first.jpg and *_high.jpg under data_flow_all_official_organized_emotion."
    )
    parser.add_argument(
        "--base-folder",
        default=str(default_base),
        help=f"data_flow_all_official_organized_emotion folder. Default: {default_base}",
    )
    parser.add_argument(
        "--skip-existing",
        action="store_true",
        help="Skip samples whose output flow JPG already exists.",
    )
    parser.add_argument(
        "--limit",
        type=int,
        default=None,
        help="Only process the first N samples. Useful for testing.",
    )
    return parser.parse_args()

if __name__ == "__main__":
    args = parse_args()
    process_casme2_base_v1(
        args.base_folder,
        skip_existing=args.skip_existing,
        limit=args.limit,
    )
