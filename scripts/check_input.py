# check_input.py <image> <H> <W> <onnx> <outdir>: the picture stretched to the
# network's size as NV12 (input.nv12, for the board), and the ONNX model's FP32
# outputs on the RGB that NV12 decodes to (<name>.ref.npy).
import sys
import cv2
import numpy as np
import onnxruntime as ort
sys.path.insert(0, __file__.rsplit('/', 1)[0])
from nv12 import rgb_to_nv12, nv12_to_rgb

img, h, w, onnx_path, out = sys.argv[1], int(sys.argv[2]), int(sys.argv[3]), sys.argv[4], sys.argv[5]
rgb = cv2.cvtColor(cv2.resize(cv2.imread(img), (w, h), interpolation=cv2.INTER_AREA), cv2.COLOR_BGR2RGB)
nv12 = rgb_to_nv12(rgb)
nv12.tofile(f"{out}/input.nv12")
x = (nv12_to_rgb(nv12, h, w) / 255.0).transpose(2, 0, 1)[None].astype(np.float32)
s = ort.InferenceSession(onnx_path, providers=["CPUExecutionProvider"])
for o, v in zip(s.get_outputs(), s.run(None, {s.get_inputs()[0].name: x})):
    np.save(f"{out}/{o.name}.ref.npy", v)
    print(o.name, v.shape)
