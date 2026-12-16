# lpr_sets.py cal <out>  : the calibration sets Pulsar2 reads, as pictures
# lpr_sets.py sim <out> <net> [<dir>] : a simulator input tree for <net>
#                                       (spotter, stn, rec) from the eval set
#
# What each network takes on the camera, and so here:
#   spotter  the look halved to 416x256, NV12 (BT.601 full range): the model
#            turns it into the RGB the spotter was trained on (its compiled-in
#            colour conversion, as the detector's), and the spotter's own
#            first layer turns that back into Y, U, V.
#   stn, rec the crop's Y, U, V bytes, packed (HxWx3), normalized by the
#            model itself, (x - 128) / 128. Pulsar2 is told they are BGR, in
#            and out, so it converts nothing: its calibration reads them with
#            OpenCV (BGR) from PNGs written from the same arrays.
import glob
import os
import shutil
import sys

import cv2
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import lpr  # noqa: E402

NAMES = {"spotter": "spot", "stn": "stn", "rec": "rec"}


def nv12(rgb):
    y, uv = lpr.rgb_to_nv12(rgb)
    return np.concatenate([y, uv.reshape(uv.shape[0], -1)])


def cal(out):
    for net, d in NAMES.items():
        dst = f"{out}/lpr/cal_png/{net}"
        shutil.rmtree(dst, ignore_errors=True)
        os.makedirs(dst)
        for p in sorted(glob.glob(f"{out}/lpr/cal/{d}/*.npy")):
            a = np.load(p)
            if net == "spotter":
                # the RGB the model's colour conversion makes of the NV12
                y, uv = lpr.rgb_to_nv12(a)
                a = cv2.cvtColor(np.clip(np.rint(lpr.nv12_to_rgb(y, uv)), 0, 255).astype(np.uint8),
                                 cv2.COLOR_RGB2BGR)
            cv2.imwrite(f"{dst}/{os.path.basename(p)[:-4]}.png", a)
        n = len(os.listdir(dst))
        os.system(f"cd {dst} && tar -cf ../{net}.tar *.png")
        print(f"{net}: {n} calibration pictures")


def sim(out, net, src=None):
    src = src or f"{out}/lpr/eval/{NAMES[net]}"
    work = f"{out}/lpr/sim/{net}"
    shutil.rmtree(work, ignore_errors=True)
    os.makedirs(f"{work}/in")
    ids = [os.path.basename(p)[:-4] for p in sorted(glob.glob(f"{src}/*.npy"))]
    with open(f"{work}/list.txt", "w") as f:
        for i in ids:
            a = np.load(f"{src}/{i}.npy")
            os.makedirs(f"{work}/in/{i}")
            (nv12(a) if net == "spotter" else a).tofile(f"{work}/in/{i}/image.bin")
            f.write(i + "\n")
    print(f"{net}: {len(ids)} simulator inputs")


if __name__ == "__main__":
    if sys.argv[1] == "cal":
        cal(sys.argv[2])
    else:
        sim(*sys.argv[2:5])
