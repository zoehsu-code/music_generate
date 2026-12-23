"""Process one deterministic shard of the Lighthouse OSSL train manifest."""
import argparse
from collections import defaultdict
import gzip
import hashlib
import json
import os
from pathlib import Path
import random
import re
import traceback

import numpy as np

from metrics import analyze, grid

ROOT = Path(os.environ.get("CUT_ROOT", "/scratch/aimusic_project_root/xvming/OSSL_Event_Alignment"))
DATA = Path(os.environ.get("OSSL_ROOT", ROOT / "data/OSSL-v2"))
VIDEO = Path(os.environ.get("VIDEO_ROOT", ROOT / "event_curves"))
MUSIC = Path(os.environ.get("MUSIC_RESULT_ROOT", ROOT / "music_event_curves/msd_l7_wav_run01"))
FAILURES = Path(__file__).resolve().parents[2] / "musicfm-28176562-failures.json"
SEED = 20261223


def movie(clip):
    return clip.split("_", 1)[0]


def read_json(path):
    return json.loads(path.read_text())


def manifest():
    entries = (DATA / "splits/train.txt").read_text().split()
    if not entries or len(set(entries)) != len(entries) or any(
        not re.fullmatch(r"\d+_\d+_\d+_\d+", x) for x in entries
    ):
        raise ValueError("Invalid or duplicate OSSL train IDs")
    excluded = {row["clip_id"] for row in read_json(FAILURES)}
    return sorted(set(entries) - excluded), sorted(set(entries) & excluded)


def check_curve(t, x):
    if (t.ndim != 1 or x.shape != t.shape or t.size < 2 or
            not np.isfinite(x).all() or not np.isfinite(t).all() or
            np.any(np.diff(t) <= 0)):
        raise ValueError("invalid timestamps or event curve")
    return t.astype(float), x.astype(float)


def load_music(clip):
    directory = MUSIC / "train" / movie(clip) / clip
    meta = directory / "metadata.json"
    duration = (read_json(meta)["duration"] if meta.exists()
                else read_json(directory / "music_metadata.json")["audio"]["duration"])
    with np.load(directory / "music_raw.npz", allow_pickle=False) as z:
        t, x = check_curve(z["timestamps"], z["raw"])
    return check_curve(t[t < duration], x[t < duration]), duration


def load_video(clip):
    directory = VIDEO / "train" / movie(clip) / clip
    meta = read_json(directory / "metadata.json")
    t, x = check_curve(np.load(directory / f"{clip}_native_timestamps.npy"),
                       np.load(directory / f"{clip}_raw_event_curve.npy"))
    frames = np.load(directory / f"{clip}_frame_timestamps.npy")
    if (meta["frame_offset"] != 1 or frames.size != x.size + 1 or
            not np.isfinite(frames).all() or np.any(np.diff(frames) <= 0)):
        raise ValueError("Expected native offset-one frame timestamps")
    return (t, x), frames, meta


def detect_cuts(path, frames):
    import cv2
    from scenedetect import SceneManager, open_video
    from scenedetect.detectors import AdaptiveDetector

    cv2.setNumThreads(1)
    stream = open_video(str(path))
    manager = SceneManager()
    manager.add_detector(AdaptiveDetector())
    count = manager.detect_scenes(video=stream, show_progress=False)
    if count != len(frames):
        raise ValueError(f"Decoded {count} frames, expected {len(frames)}")
    return [float(frames[start.get_frames()])
            for start, _ in manager.get_scene_list(start_in_scene=True)[1:]]


def nonoverlap(a, b):
    a0, a1 = map(int, a.split("_")[-2:])
    b0, b1 = map(int, b.split("_")[-2:])
    return a != b and (a1 <= b0 or b1 <= a0)


def choose_donors(clip, groups, movies, rng):
    own = movie(clip)
    choices = [x for x in groups[own] if nonoverlap(clip, x)]
    result = {}
    if choices:
        result["within"] = str(rng.choice(choices))
    if len(movies) > 1:
        other = own
        while other == own:
            other = movies[int(rng.integers(len(movies)))]
        result["cross"] = str(rng.choice(groups[other]))
    return result


def process(clip, groups, movies):
    seed = int.from_bytes(hashlib.sha256(clip.encode()).digest()[:8], "little")
    rng = np.random.default_rng([SEED, seed])
    video, frames, meta = load_video(clip)
    music, duration = load_music(clip)
    gap = duration - meta["duration"]
    if abs(gap) > 0.1:
        return dict(status="duration_mismatch", duration_gap=gap)
    if min(video[0][-1], music[0][-1]) - max(video[0][0], music[0][0]) < 5.08:
        return dict(status="short_support")
    path = DATA / "train/video" / movie(clip) / f"{clip}.mp4"
    cuts = detect_cuts(path, frames)
    ids = choose_donors(clip, groups, movies, rng)
    donors = {k: load_music(v)[0] for k, v in ids.items()}
    t, v, m = grid(video, music)
    scores = analyze(t, v, m, cuts, donors, rng)
    return dict(status="ok" if "full" in scores else "flat", cuts=cuts,
                donors=ids, duration_gap=gap, scores=scores)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("output", type=Path)
    p.add_argument("--limit", type=int, default=0)
    p.add_argument("--shard", type=int, default=0)
    p.add_argument("--shards", type=int, default=1)
    args = p.parse_args()
    if not 0 <= args.shard < args.shards or args.limit < 0:
        p.error("Invalid shard or limit")
    all_ids, excluded = manifest()
    groups = defaultdict(list)
    for clip in all_ids:
        groups[movie(clip)].append(clip)
    movies = sorted(groups)
    selected = all_ids.copy()
    random.Random(SEED).shuffle(selected)
    selected = selected[:args.limit or None]
    if len(selected) < args.shards:
        p.error("More shards than selected clips")
    out = args.output
    out.mkdir(parents=True, exist_ok=True)
    config = dict(seed=SEED, shards=args.shards, selected=selected, excluded=excluded,
                  data=str(DATA), video=str(VIDEO), music=str(MUSIC),
                  manifest_hash=hashlib.sha256("\n".join(all_ids).encode()).hexdigest(),
                  code={f.name: hashlib.sha256(f.read_bytes()).hexdigest()
                        for f in Path(__file__).parent.glob("*.py")})
    cfg = out / "config.json"
    temp = out / f"config.{args.shard}.tmp"
    temp.write_text(json.dumps(config, indent=2))
    try:
        os.link(temp, cfg)
    except FileExistsError:
        if read_json(cfg) != config:
            raise RuntimeError("Run settings changed. Choose a new output directory.")
    finally:
        temp.unlink()

    failures = 0
    for i, clip in enumerate(selected[args.shard::args.shards], 1):
        target = out / "clips" / movie(clip) / f"{clip}.json.gz"
        if target.exists():
            continue
        target.parent.mkdir(parents=True, exist_ok=True)
        try:
            row = process(clip, groups, movies)
            tmp = target.with_suffix(".tmp")
            with gzip.open(tmp, "wt", compresslevel=2) as fp:
                json.dump(row, fp, allow_nan=False)
            tmp.replace(target)
        except Exception:
            traceback.print_exc()
            print("Failed:", clip, flush=True)
            failures += 1
            if failures >= 10:
                break
        if i % 50 == 0:
            print(f"Shard {args.shard}: processed {i}", flush=True)
    if failures:
        raise RuntimeError(f"{failures} errors. Fix inputs and resume with the same run ID.")
    print(f"Shard {args.shard} complete")


if __name__ == "__main__":
    main()
