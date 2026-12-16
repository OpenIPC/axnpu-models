# eval.py <model.onnx> <model.axmodel> <eval image dir> <labels dir> <out.md> <coco ids>
#
# Scores the compiled int8 network against its FP32 ONNX on held-out images.
# The int8 side is Pulsar2's simulator (`pulsar2 run`), which gives what an
# AX620E's NPU gives bit for bit (README: established on a board, every output
# equal); the FP32 side is onnxruntime on the RGB the same NV12 decodes to, so
# the comparison measures quantization and nothing else.
#
# <coco ids>: the COCO class of each of the model's class channels, in order
# (models.txt). The same two checks as OpenIPC/xmnpu-models' and
# nvtnpu-models' eval.py, either failing exits non-zero:
#   - mAP50-95 against the images' labels: int8 may lose at most MAX_MAP_DROP;
#   - every FP32 detection at or above PASS_SCORE needs an int8 one of the same
#     class overlapping it by PASS_IOU, and the other way round, the other side
#     scoring down to PASS_SCORE - MARGIN; at most MAX_UNMATCHED go without.
import glob
import os
import shutil
import subprocess
import sys

import cv2
import numpy as np
import onnxruntime as ort
import torch
from ultralytics.utils.metrics import ap_per_class, box_iou

here = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, here)
from nv12 import rgb_to_nv12, nv12_to_rgb  # noqa: E402

PASS_SCORE, PASS_IOU, MARGIN = 0.5, 0.6, 0.1
MAX_MAP_DROP, MAX_UNMATCHED = 0.015, 0.05


def decode(outs, h, conf, iou=0.45):
    """YOLOv8 DFL decode and per-class NMS: [(x1, y1, x2, y2, score, cls)].
    The same decode as OpenIPC/xmnpu-models' scripts/eval.py."""
    det = []
    for box, cls in zip(outs[0::2], outs[1::2]):
        _, gh, gw = box.shape
        stride = h / gh
        p = 1 / (1 + np.exp(-cls.reshape(cls.shape[0], -1)))
        c, s = p.argmax(0), p.max(0)
        for i in np.nonzero(s > conf)[0]:
            d = box.reshape(4, 16, -1)[:, :, i]
            d = np.exp(d - d.max(1, keepdims=True))
            dist = (d / d.sum(1, keepdims=True) * np.arange(16)).sum(1) * stride
            cx, cy = (i % gw + 0.5) * stride, (i // gw + 0.5) * stride
            det.append((cx - dist[0], cy - dist[1], cx + dist[2], cy + dist[3], s[i], c[i]))
    det.sort(key=lambda d: -d[4])
    kept = []
    for d in det:
        if all(k[5] != d[5] or overlap(k, d) <= iou for k in kept):
            kept.append(d)
    return kept


def overlap(a, b):
    w = min(a[2], b[2]) - max(a[0], b[0])
    h = min(a[3], b[3]) - max(a[1], b[1])
    if w <= 0 or h <= 0:
        return 0.0
    i = w * h
    return i / ((a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - i)


def labels(path, H, W, coco):
    gt = []
    if os.path.exists(path):
        for line in open(path):
            c, cx, cy, w, h = map(float, line.split())
            if int(c) in coco:
                gt.append((coco[int(c)], (cx - w / 2) * W, (cy - h / 2) * H, (cx + w / 2) * W, (cy + h / 2) * H))
    return np.array(gt).reshape(-1, 5)


def tp_matrix(d, gt, iouv):
    tp = np.zeros((len(d), len(iouv)), bool)
    if len(d) and len(gt):
        iou = box_iou(torch.tensor(gt[:, 1:]), torch.tensor(d[:, :4])).numpy()
        for j, thr in enumerate(iouv):
            m = np.argwhere((iou >= thr) & (gt[:, :1] == d[:, 5][None]))
            if len(m):
                m = m[np.argsort(-iou[m[:, 0], m[:, 1]])]
                m = m[np.unique(m[:, 1], return_index=True)[1]]
                m = m[np.unique(m[:, 0], return_index=True)[1]]
                tp[m[:, 1], j] = True
    return tp


def simulate(model, inp, nv12s, work):
    """The compiled model on each NV12 picture, in Pulsar2's simulator."""
    shutil.rmtree(work, ignore_errors=True)
    os.makedirs(f'{work}/in')
    with open(f'{work}/list.txt', 'w') as f:
        for i, x in enumerate(nv12s):
            os.makedirs(f'{work}/in/{i}')
            x.tofile(f'{work}/in/{i}/{inp}.bin')
            f.write(f'{i}\n')
    rel = lambda p: os.path.relpath(p, os.path.dirname(here))
    subprocess.run([f'{here}/pulsar2.sh', 'run', '--model', rel(model), '--input_dir', rel(f'{work}/in'),
                    '--output_dir', rel(f'{work}/out'), '--list', rel(f'{work}/list.txt')],
                   check=True, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    return [f'{work}/out/{i}' for i in range(len(nv12s))]


def main(onnx_path, model, img_dir, label_dir, out_md, coco_ids):
    coco = {int(c): i for i, c in enumerate(coco_ids.split(','))}
    sess = ort.InferenceSession(onnx_path, providers=['CPUExecutionProvider'])
    inp = sess.get_inputs()[0]
    H, W = inp.shape[2], inp.shape[3]
    outs = [o.name for o in sess.get_outputs()]
    imgs = sorted(glob.glob(os.path.join(img_dir, '*.jpg')))
    assert imgs and os.path.isdir(label_dir), (img_dir, label_dir)
    nv12s = [rgb_to_nv12(cv2.cvtColor(cv2.resize(cv2.imread(p), (W, H), interpolation=cv2.INTER_AREA),
                                      cv2.COLOR_BGR2RGB)) for p in imgs]
    sim = simulate(model, inp.name, nv12s, model + '.eval')
    iouv = np.linspace(0.5, 0.95, 10)
    stats = {'fp32': [], 'int8': []}
    ref_n = unmatched = 0
    for p, x, sdir in zip(imgs, nv12s, sim):
        rgb = (nv12_to_rgb(x, H, W) / 255.0).transpose(2, 0, 1)[None].astype(np.float32)
        fp = dict(zip(outs, sess.run(None, {inp.name: rgb})))
        dets = {
            'fp32': [fp[o][0] for o in outs],
            'int8': [np.fromfile(f'{sdir}/{o}.bin', np.float32).reshape(fp[o].shape[1:]) for o in outs],
        }
        gt = labels(os.path.join(label_dir, os.path.basename(p)[:-4] + '.txt'), H, W, coco)
        sure, near = {}, {}
        for k, o in dets.items():
            d = np.array(decode(o, H, 0.001)).reshape(-1, 6)
            sure[k] = [e for e in d if e[4] >= PASS_SCORE]
            near[k] = [e for e in d if e[4] >= PASS_SCORE - MARGIN]
            stats[k].append((tp_matrix(d, gt, iouv), d[:, 4], d[:, 5], gt[:, 0]))
        ref_n += len(sure['fp32'])
        for a, b in (('fp32', 'int8'), ('int8', 'fp32')):
            unmatched += sum(1 for d in sure[a] if not any(e[5] == d[5] and overlap(d, e) >= PASS_IOU for e in near[b]))
    res = {}
    for k, st in stats.items():
        tp, conf, pc, tc = [np.concatenate(z, 0) for z in zip(*st)]
        r = ap_per_class(tp, conf, pc, tc)
        ap = r[5] if isinstance(r, tuple) else r['ap']
        res[k] = (float(ap[:, 0].mean()), float(ap.mean()))
    drop = res['fp32'][1] - res['int8'][1]
    frac = unmatched / max(ref_n, 1)
    ok = drop <= MAX_MAP_DROP and frac <= MAX_UNMATCHED
    name = os.path.basename(model)
    with open(out_md, 'a') as f:
        f.write(f'| {name} | {len(imgs)} | {res["fp32"][0]:.3f} / {res["fp32"][1]:.3f} | '
                f'{res["int8"][0]:.3f} / {res["int8"][1]:.3f} | {unmatched} of {ref_n} | {"pass" if ok else "FAIL"} |\n')
    print(name, res, f'unmatched {unmatched}/{ref_n}', 'pass' if ok else 'FAIL')
    sys.exit(0 if ok else 1)


if __name__ == '__main__':
    main(*sys.argv[1:7])
