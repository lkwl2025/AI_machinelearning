"""
영상에서 MediaPipe BlazePose world landmark(33 joints)를 뽑아 npz로 저장한다.

제공 코드에서 바꾼 점
  - 검출 실패 프레임을 버리지 않고 NaN으로 남긴다 (원본은 건너뛰어서 시간축에 구멍이 생김)
  - fps / 프레임 수 / 해상도를 함께 저장
  - 영상마다 Pose 인스턴스를 새로 만든다 (추적 상태가 다음 영상으로 넘어가지 않게)
  - 최고 해상도 스트림을 고른다
  - --class-name 으로 라벨 폴더에 바로 저장

사용:
  python p1_create_raw_keypoints.py --url "<youtube url>" --class-name squat
  python p1_create_raw_keypoints.py --video ./my_clip.mp4 --class-name squat
"""

import os
import json
import argparse

import cv2
import numpy as np
import pandas as pd
import mediapipe as mp
from pytubefix import YouTube

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
RAW_VIDEO_DIR = os.path.join(ROOT, "data", "raw_videos")
RAW_KEYPOINT_DIR = os.path.join(ROOT, "data", "raw_keypoints")

os.makedirs(RAW_VIDEO_DIR, exist_ok=True)
os.makedirs(RAW_KEYPOINT_DIR, exist_ok=True)

N_LANDMARKS = 33
mp_pose = mp.solutions.pose

URL_SETS = {
    "squat": [],
    "lunge": [],
    "jumping_jack": [],
}


def safe_name(text):
    for ch in '/\\:*?"<>|':
        text = text.replace(ch, "_")
    return text.replace(" ", "_")[:80]


def download_youtube(url, out_dir):
    yt = YouTube(url)
    name = safe_name(yt.title)
    filepath = os.path.join(out_dir, f"{name}.mp4")

    if os.path.exists(filepath):
        print(f"[skip] already downloaded: {filepath}")
        return filepath, name

    stream = (yt.streams
              .filter(progressive=True, file_extension="mp4")
              .order_by("resolution").desc().first())
    if stream is None:
        stream = yt.streams.filter(file_extension="mp4").first()

    stream.download(output_path=out_dir, filename=f"{name}.mp4")
    print(f"[download] {filepath} ({stream.resolution})")
    return filepath, name


def extract_3d_keypoints(video_path, out_dir=RAW_KEYPOINT_DIR, name="Data",
                         model_complexity=2, smooth_landmarks=True,
                         min_detection_confidence=0.5, min_tracking_confidence=0.5,
                         drop_undetected=False):
    cap = cv2.VideoCapture(video_path)
    if not cap.isOpened():
        raise RuntimeError(f"cannot open video: {video_path}")
    # 휴대폰 세로 영상(회전 메타데이터 90°)을 똑바로 세워서 읽는다.
    # 이게 없으면 사람이 옆으로 누운 이미지가 MediaPipe에 들어간다.
    cap.set(cv2.CAP_PROP_ORIENTATION_AUTO, 1)

    fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
    width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))

    pose_model = mp_pose.Pose(
        static_image_mode=False,
        model_complexity=model_complexity,
        smooth_landmarks=smooth_landmarks,
        enable_segmentation=False,
        min_detection_confidence=min_detection_confidence,
        min_tracking_confidence=min_tracking_confidence,
    )

    pose_rows = []
    img_rows = []
    missing_frames = []
    frame_idx = 0
    detected = 0

    while True:
        ret, frame = cap.read()
        if not ret:
            break

        rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        res = pose_model.process(rgb)

        if res.pose_world_landmarks:
            detected += 1
            for i, lm in enumerate(res.pose_world_landmarks.landmark):
                pose_rows.append([frame_idx, i, lm.x, -lm.y, lm.z, lm.visibility])
            if res.pose_landmarks:
                for lm in res.pose_landmarks.landmark:
                    img_rows.append([lm.x, lm.y])
            else:
                for _ in range(N_LANDMARKS):
                    img_rows.append([np.nan, np.nan])
        else:
            missing_frames.append(frame_idx)
            if not drop_undetected:
                for i in range(N_LANDMARKS):
                    pose_rows.append([frame_idx, i, np.nan, np.nan, np.nan, 0.0])
            for _ in range(N_LANDMARKS):
                img_rows.append([np.nan, np.nan])

        frame_idx += 1

    cap.release()
    pose_model.close()

    total = frame_idx
    if total == 0:
        raise RuntimeError(f"no frames read: {video_path}")

    df = pd.DataFrame(pose_rows,
                      columns=["frame", "landmark", "x", "y", "z", "visibility"])

    img = np.asarray(img_rows, dtype=np.float64).reshape(-1, N_LANDMARKS, 2)
    outside = (img < 0.0) | (img > 1.0)
    outside = outside.any(axis=2)
    out_rate = float(np.nanmean(outside.any(axis=1)))
    out_per_joint = outside.mean(axis=0)

    os.makedirs(out_dir, exist_ok=True)
    out_path = os.path.join(out_dir, f"{name}.npz")
    np.savez(out_path,
             data=df.to_numpy(dtype=np.float64),
             image_xy=img,
             fps=np.float64(fps),
             total_frames=np.int64(total),
             detected_frames=np.int64(detected),
             missing_frames=np.asarray(missing_frames, dtype=np.int64),
             width=np.int64(width),
             height=np.int64(height))

    meta = {
        "name": name,
        "video_path": os.path.relpath(video_path, ROOT),
        "fps": round(float(fps), 3),
        "resolution": f"{width}x{height}",
        "total_frames": int(total),
        "detected_frames": int(detected),
        "missing_frames": int(total - detected),
        "detection_rate": round(detected / total, 4),
        "model_complexity": model_complexity,
        "smooth_landmarks": bool(smooth_landmarks),
        "min_detection_confidence": min_detection_confidence,
        "min_tracking_confidence": min_tracking_confidence,
        "drop_undetected": bool(drop_undetected),
        "out_of_frame_rate": round(out_rate, 4),
        "out_of_frame_top_joints": {
            str(j): round(float(out_per_joint[j]), 4)
            for j in np.argsort(out_per_joint)[::-1][:5]
            if out_per_joint[j] > 0.01
        },
    }
    with open(os.path.join(out_dir, f"{name}_meta.json"), "w", encoding="utf-8") as f:
        json.dump(meta, f, indent=2, ensure_ascii=False)

    print(f"[saved] {out_path}")
    print(f"        {detected}/{total} frames detected "
          f"({detected / total * 100:.1f}%), fps {fps:.2f}, {width}x{height}")
    if missing_frames:
        print(f"        missing: {len(missing_frames)} frames {missing_frames[:10]}"
              f"{' ...' if len(missing_frames) > 10 else ''}")
    print(f"        out of frame: {out_rate * 100:.1f}% of frames")
    for j in np.argsort(out_per_joint)[::-1][:5]:
        if out_per_joint[j] > 0.01:
            print(f"          landmark {j:2d}: {out_per_joint[j] * 100:.1f}%")

    return out_path, meta


def parse_args():
    p = argparse.ArgumentParser(description="extract 3D keypoints from video")
    p.add_argument("--url", action="append", default=None)
    p.add_argument("--video", action="append", default=None,
                   help="local video file (for self-recorded clips)")
    p.add_argument("--class-name", default=None,
                   help="label folder under data/raw_keypoints")
    p.add_argument("--model-complexity", type=int, default=2, choices=[0, 1, 2])
    p.add_argument("--no-smooth-landmarks", action="store_true",
                   help="turn off MediaPipe's own landmark smoothing")
    p.add_argument("--min-detection-confidence", type=float, default=0.5)
    p.add_argument("--min-tracking-confidence", type=float, default=0.5)
    p.add_argument("--drop-undetected", action="store_true",
                   help="drop frames without detection, like the original code")
    p.add_argument("--suffix", default="", help="appended to the output file name")
    return p.parse_args()


def run_one(src, is_url, out_dir, args):
    if is_url:
        video_path, name = download_youtube(src, RAW_VIDEO_DIR)
    else:
        video_path = os.path.abspath(src)
        name = safe_name(os.path.splitext(os.path.basename(video_path))[0])

    extract_3d_keypoints(
        video_path,
        out_dir=out_dir,
        name=name + args.suffix,
        model_complexity=args.model_complexity,
        smooth_landmarks=not args.no_smooth_landmarks,
        min_detection_confidence=args.min_detection_confidence,
        min_tracking_confidence=args.min_tracking_confidence,
        drop_undetected=args.drop_undetected,
    )


def main():
    args = parse_args()
    jobs = []

    if args.url or args.video:
        out_dir = RAW_KEYPOINT_DIR
        if args.class_name:
            out_dir = os.path.join(RAW_KEYPOINT_DIR, args.class_name)
        jobs += [(u, True, out_dir) for u in (args.url or [])]
        jobs += [(v, False, out_dir) for v in (args.video or [])]
    else:
        for class_name, urls in URL_SETS.items():
            out_dir = os.path.join(RAW_KEYPOINT_DIR, class_name)
            jobs += [(u, True, out_dir) for u in urls]

    if not jobs:
        print("nothing to do. pass --url / --video, or fill URL_SETS.")
        return

    print(f"{len(jobs)} video(s)\n")
    for i, (src, is_url, out_dir) in enumerate(jobs, 1):
        print(f"--- [{i}/{len(jobs)}] {src}")
        try:
            run_one(src, is_url, out_dir, args)
        except Exception as e:
            print(f"[failed] {src}\n         {type(e).__name__}: {e}")
        print()


if __name__ == "__main__":
    main()
