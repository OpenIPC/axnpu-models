# lpr_eval.py rects <out>  : the rectified plates the int8 STN asks for, from
#                            its simulator outputs, for the recognizer's run
# lpr_eval.py report <out> : the int8 plate pipeline against FP32 on the eval
#                            set; writes <out>/lpr_eval.md, non-zero on a failure
#
# The int8 side is Pulsar2's simulator, which gives what the AX620E's NPU
# gives bit for bit (README), through the steps the camera takes: the
# spotter on the look's NV12, the STN on the crop's Y, U, V bytes, the
# recognizer on the crop the int8 STN rectified. The FP32 side is onnxruntime
# on the same inputs (the spotter on the RGB its compiled-in conversion makes
# of the NV12). The gate is OpenIPC/nvtnpu-models', on synthetic plates the
# FP32 models were never trained on: the spotter finds the plate where it was
# pasted (IoU >= 0.5) on at least FIND of them in FP32 and int8 finds it on at
# least PASS of those, and at the camera's score on CAMERA_PASS; int8 reads
# the same text on at least READ of the ones FP32 reads right; and the
# recognizer's features keep a mean cosine similarity of at least COS.
import glob
import os
import sys

import numpy as np
import onnxruntime as ort

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import lpr  # noqa: E402

FIND, PASS, READ, COS = 0.60, 0.92, 0.90, 0.98
CAMERA_PASS, READ_FP = 0.85, 0.25
CAMERA_SCORE = 0.40  # the score majestic reads a plate from
SPOT_SCORE = 0.10    # here any plate the spotter rates at all is compared

mode, out = sys.argv[1], sys.argv[2]
ev, sim = f"{out}/lpr/eval", f"{out}/lpr/sim"
G = lpr.tps_matrix()
ids = [os.path.basename(p)[:-4] for p in sorted(glob.glob(f"{ev}/stn/*.npy"))]


def q(net, i, name, shape):
    return np.fromfile(f"{sim}/{net}/out/{i}/{name}.bin", np.float32).reshape(shape)


if mode == "rects":
    os.makedirs(f"{ev}/rec_q", exist_ok=True)
    for i in ids:
        crop = np.load(f"{ev}/stn/{i}.npy")
        np.save(f"{ev}/rec_q/{i}.npy", lpr.rectify(crop, G, q("stn", i, "ctrl_raw", (40,))))
    sys.exit(0)


def box_iou(a, b):
    ax0, ay0 = a.min(0); ax1, ay1 = a.max(0)
    bx0, by0 = b.min(0); bx1, by1 = b.max(0)
    w, h = min(ax1, bx1) - max(ax0, bx0), min(ay1, by1) - max(ay0, by0)
    if w <= 0 or h <= 0:
        return 0.0
    i = w * h
    return i / ((ax1 - ax0) * (ay1 - ay0) + (bx1 - bx0) * (by1 - by0) - i)


sess = lambda n: ort.InferenceSession(f"{out}/onnx/lpr_{n}.onnx", providers=["CPUExecutionProvider"])  # noqa: E731
spot, stn, rec = sess("spotter"), sess("stn"), sess("rec")
norm = lambda u8: ((u8.astype(np.float32) - 128) / 128).transpose(2, 0, 1)[None]  # noqa: E731
dec = lpr.Decoder(f"{out}/lpr_dec.bin")
truth = open(f"{ev}/plates.txt").read().split()
where = np.load(f"{ev}/quads.npy")
fp_found = both_found = same_text = fp_ok = q_ok = kept = cam_fp = cam_both = 0
cos = []
for k, i in enumerate(ids):
    y, uv = lpr.rgb_to_nv12(np.load(f"{ev}/spot/{i}.npy"))
    x = lpr.nv12_to_rgb(y, uv).astype(np.float32).transpose(2, 0, 1)[None]
    o8, o16 = spot.run(None, {"image": x})
    a, b = lpr.spot_best(o8[0], o16[0], SPOT_SCORE), None
    q8, q16 = q("spotter", i, "obb_s8", o8.shape[1:]), q("spotter", i, "obb_s16", o16.shape[1:])
    b = lpr.spot_best(q8, q16, SPOT_SCORE)
    hit = lambda d: d is not None and box_iou(d, where[k]) >= 0.5  # noqa: E731
    fp_found += hit(a)
    both_found += hit(a) and hit(b)
    ca, cb = lpr.spot_best(o8[0], o16[0], CAMERA_SCORE), lpr.spot_best(q8, q16, CAMERA_SCORE)
    cam_fp += hit(ca)
    cam_both += hit(ca) and hit(cb)

    crop = np.load(f"{ev}/stn/{i}.npy")
    r = stn.run(None, {"image": norm(crop)})[0].reshape(-1)
    feat, proj = rec.run(None, {"image": norm(lpr.rectify(crop, G, r))})
    t_fp = dec(feat[0, :, 0, :].T, proj[0, :, 0, :].T)
    fq = q("rec", i, "feat", feat.shape[1:])[:, 0, :].T
    pq = q("rec", i, "proj", proj.shape[1:])[:, 0, :].T
    t_q = dec(fq, pq)
    same_text += t_fp == t_q
    fp_ok += t_fp == truth[k]
    q_ok += t_q == truth[k]
    kept += t_fp == truth[k] and t_q == t_fp
    f, g = feat[0, :, 0, :].T.ravel(), fq.ravel()
    cos.append(float(f @ g / (np.linalg.norm(f) * np.linalg.norm(g) + 1e-12)))
n = len(ids)
rows = ["| check | FP32 against int8 (Pulsar2's simulator, bit-exact with the NPU) |", "|---|---|",
        f"| spotter: the pasted plate found, FP32 | {fp_found}/{n} |",
        f"| spotter: int8 finds it too | {both_found}/{fp_found} |",
        f"| spotter at the camera's {CAMERA_SCORE:.2f}: FP32, and int8 too | {cam_fp}/{n}, {cam_both}/{cam_fp} |",
        f"| recognizer: the same text where FP32 reads it right | {kept}/{fp_ok} |",
        f"| recognizer: features, mean cosine similarity | {np.mean(cos):.4f} |",
        f"| recognizer: the same text, all | {same_text}/{n} |",
        f"| synthetic plates read right, FP32 / int8 | {fp_ok}/{n} / {q_ok}/{n} |"]
ok = (fp_found >= FIND * n and both_found >= PASS * fp_found
      and cam_both >= CAMERA_PASS * cam_fp and fp_ok >= READ_FP * n
      and kept >= READ * fp_ok and np.mean(cos) >= COS)
open(f"{out}/lpr_eval.md", "w").write("\n".join(rows) + "\n")
print("\n".join(rows))
sys.exit(0 if ok else 1)
