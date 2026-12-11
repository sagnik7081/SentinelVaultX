"""
Held-out evaluation for SentinelVaultX face verification.

Mirrors detect.py: InsightFace buffalo_l, faces[0], min cosine distance to the
enrolled gallery, accept if distance < threshold.

Gallery  = part of YOUR photos (enrollment split)
Genuine  = the rest of YOUR photos (never enrolled)
Impostor = photos of other people

Usage examples
--------------
# contiguous split (best if filenames are sequential / sessions are grouped)
python eval_sentinelvaultx.py --authorized dataset/authorized --impostors dataset/unauthorized

# hold out a condition entirely, e.g. test only on images whose path contains "glasses"
python eval_sentinelvaultx.py --authorized dataset/authorized --impostors dataset/unauthorized \
    --test-substr glasses

Outputs: printed tables + eval_results.csv (threshold sweep) + eval_distances.npz
"""
import argparse
import csv
import os
import pickle
import random
import re
import time
from collections import defaultdict

import cv2
import numpy as np

try:
    from tqdm import tqdm
except ImportError:  # progress bar is optional
    def tqdm(it, **kw):
        return it

EXTS = (".jpg", ".jpeg", ".png", ".bmp", ".webp")


def natural_key(path):
    """face_2.jpg < face_10.jpg (plain sorted() would put face_10 before face_2)."""
    return [int(t) if t.isdigit() else t.lower() for t in re.split(r"(\d+)", path)]


def list_images(root):
    out = []
    for r, _, files in os.walk(root):
        for f in files:
            if f.lower().endswith(EXTS):
                out.append(os.path.join(r, f))
    return sorted(out, key=natural_key)


def split_gallery_test(paths, enroll_frac, mode, test_substr, seed, gap):
    """Return (enroll_paths, genuine_test_paths).

    contiguous: within each folder, first enroll_frac of frames (in capture order)
    enroll, then `gap` frames are skipped, the remainder test. The gap stops
    near-identical neighbouring video frames from landing on both sides.
    """
    if test_substr:
        test_set = {p for p in paths if test_substr.lower() in p.lower()}
        return [p for p in paths if p not in test_set], [p for p in paths if p in test_set]
    if mode == "random":
        rng = random.Random(seed)
        paths = paths[:]
        rng.shuffle(paths)
        k = int(len(paths) * enroll_frac)
        return paths[:k], paths[k:]
    groups = defaultdict(list)
    for p in paths:
        groups[os.path.dirname(p)].append(p)
    enroll, test = [], []
    for g in groups.values():
        g = sorted(g, key=natural_key)
        k = int(len(g) * enroll_frac)
        enroll += g[:k]
        test += g[k + gap:]
    return enroll, test


def metrics_at(threshold, genuine_d, impostor_d):
    """Distances are np arrays; np.inf means 'no face detected' (always rejected)."""
    g_accept = np.sum(genuine_d < threshold)
    i_accept = np.sum(impostor_d < threshold)
    frr = 1 - g_accept / max(len(genuine_d), 1)
    far = i_accept / max(len(impostor_d), 1)
    total = len(genuine_d) + len(impostor_d)
    acc = (g_accept + (len(impostor_d) - i_accept)) / max(total, 1)
    return frr, far, acc


def equal_error_rate(genuine_d, impostor_d):
    ths = np.linspace(0.0, 1.2, 1201)
    best = min(
        ths,
        key=lambda t: abs(metrics_at(t, genuine_d, impostor_d)[0]
                          - metrics_at(t, genuine_d, impostor_d)[1]),
    )
    frr, far, _ = metrics_at(best, genuine_d, impostor_d)
    return best, (frr + far) / 2


def min_cosine_distance(emb, gallery):
    """Same quantity as scipy.spatial.distance.cosine used in detect.py, vectorised."""
    e = emb / np.linalg.norm(emb)
    g = gallery / np.linalg.norm(gallery, axis=1, keepdims=True)
    return float(np.min(1.0 - g @ e))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--authorized", required=True, help="folder with YOUR photos (searched recursively)")
    ap.add_argument("--impostors", required=True, help="folder with other people's photos")
    ap.add_argument("--enroll-frac", type=float, default=0.7)
    ap.add_argument("--split", choices=["contiguous", "random"], default="contiguous")
    ap.add_argument("--test-substr", default=None,
                    help="hold out every authorized image whose path contains this text (e.g. glasses, dark)")
    ap.add_argument("--gap", type=int, default=30,
                    help="frames skipped between enroll and test chunks (contiguous mode); 30 ~ 1s of video")
    ap.add_argument("--threshold", type=float, default=0.5, help="operating point used in detect.py")
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--ctx-id", type=int, default=0, help="0 = GPU, -1 = CPU (same as detect.py uses 0)")
    ap.add_argument("--max-impostors", type=int, default=0, help="0 = use all")
    ap.add_argument("--enroll-step", type=int, default=1,
                    help="use every Nth enrollment frame (neighbouring frames are near-identical); e.g. 5")
    ap.add_argument("--test-step", type=int, default=1, help="use every Nth genuine test frame; e.g. 3")
    ap.add_argument("--det-size", type=int, default=640, help="detector input size (detect.py uses 640)")
    ap.add_argument("--cache", default="eval_cache.pkl",
                    help="embeddings are cached here so an interrupted run can resume ('' to disable)")
    args = ap.parse_args()

    from insightface.app import FaceAnalysis

    app = FaceAnalysis(name="buffalo_l")
    app.prepare(ctx_id=args.ctx_id, det_size=(args.det_size, args.det_size))

    timings = []
    cache = {}
    cache_file = f"{args.cache}.{args.det_size}" if args.cache else None
    if cache_file and os.path.exists(cache_file):
        with open(cache_file, "rb") as fh:
            cache = pickle.load(fh)
        print(f"loaded {len(cache)} cached embeddings from {cache_file}")
    new_count = [0]

    def save_cache():
        if cache_file:
            with open(cache_file, "wb") as fh:
                pickle.dump(cache, fh)

    def embed(path, record_time=False):
        if path in cache:
            emb, dt = cache[path]
        else:
            img = cv2.imread(path)
            if img is None:
                cache[path] = (None, None)
                return None
            t0 = time.perf_counter()
            faces = app.get(img)
            dt = (time.perf_counter() - t0) * 1000
            emb = faces[0].embedding if len(faces) else None  # mirrors detect.py
            cache[path] = (emb, dt)
            new_count[0] += 1
            if new_count[0] % 200 == 0:
                save_cache()
        if record_time and dt is not None:
            timings.append(dt)
        return emb

    auth = list_images(args.authorized)
    imps = list_images(args.impostors)
    if args.max_impostors:
        random.Random(args.seed).shuffle(imps)
        imps = imps[: args.max_impostors]
    if not auth or not imps:
        raise SystemExit(f"Found {len(auth)} authorized and {len(imps)} impostor images; need both.")

    enroll_p, genuine_p = split_gallery_test(auth, args.enroll_frac, args.split, args.test_substr, args.seed, args.gap)
    enroll_p = enroll_p[:: max(args.enroll_step, 1)]
    genuine_p = genuine_p[:: max(args.test_step, 1)]
    print(f"authorized total={len(auth)} -> enroll={len(enroll_p)}, genuine test={len(genuine_p)}; impostors={len(imps)}")
    if not enroll_p or not genuine_p:
        raise SystemExit("Split produced an empty enrollment or test set.")

    # warm-up so first-call overhead does not distort latency
    for p in enroll_p[:3]:
        embed(p)
    print('computing enrollment embeddings...')

    gallery, enroll_fail = [], 0
    for p in tqdm(enroll_p, desc='enroll'):
        e = embed(p)
        if e is None:
            enroll_fail += 1
        else:
            gallery.append(e)
    save_cache()
    gallery = np.array(gallery)
    print(f"gallery size={len(gallery)} (no face found in {enroll_fail} enrollment images)")

    def distances(paths):
        d, nodet = [], 0
        for p in tqdm(paths, desc='test'):
            e = embed(p, record_time=True)
            if e is None:
                d.append(np.inf)  # no detection => rejected
                nodet += 1
            else:
                d.append(min_cosine_distance(e, gallery))
        return np.array(d), nodet

    try:
        g_d, g_nodet = distances(genuine_p)
        i_d, i_nodet = distances(imps)
    finally:
        save_cache()

    print(f"\nNo face detected: genuine {g_nodet}/{len(g_d)}, impostor {i_nodet}/{len(i_d)}")
    print(f"Detect+embed latency (ms/image, n={len(timings)}): "
          f"mean={np.mean(timings):.1f}  median={np.median(timings):.1f}  p95={np.percentile(timings, 95):.1f}")
    print("(Still images, ctx_id=%d; includes cached timings from earlier runs. Report your hardware.)" % args.ctx_id)

    frr, far, acc = metrics_at(args.threshold, g_d, i_d)
    print(f"\n=== At threshold {args.threshold} (detect.py setting) ===")
    print(f"False reject rate (you rejected): {frr*100:.2f}%  ({int(round(frr*len(g_d)))}/{len(g_d)})")
    print(f"False accept rate (stranger accepted): {far*100:.2f}%  ({int(np.sum(i_d < args.threshold))}/{len(i_d)})")
    print(f"Overall accuracy: {acc*100:.2f}%  (note: depends on genuine/impostor mix)")
    t_eer, eer = equal_error_rate(g_d, i_d)
    print(f"Equal error rate: {eer*100:.2f}% at threshold {t_eer:.3f}")

    print("\n=== Threshold sweep ===")
    print(f"{'thr':>5} {'FRR %':>8} {'FAR %':>8} {'acc %':>8}")
    rows = []
    for t in np.arange(0.30, 0.701, 0.05):
        f, a, c = metrics_at(t, g_d, i_d)
        rows.append((round(float(t), 2), f * 100, a * 100, c * 100))
        print(f"{t:5.2f} {f*100:8.2f} {a*100:8.2f} {c*100:8.2f}")

    with open("eval_results.csv", "w", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(["threshold", "FRR_pct", "FAR_pct", "accuracy_pct"])
        w.writerows(rows)
    np.savez("eval_distances.npz", genuine=g_d, impostor=i_d)
    print("\nSaved eval_results.csv and eval_distances.npz")


if __name__ == "__main__":
    main()