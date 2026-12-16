# axnpu-models

Networks compiled for the NPU of Axera's AX620E family (AX620Q, AX630C), for
majestic's object detection and licence-plate reading on OpenIPC firmware.
They are compiled by Axera's Pulsar2 for **one half** of the NPU (`NPU1`): the
camera starts the NPU split in two, and AI-ISP's denoiser runs on the other
half.

| model | input | what | NPU time on an AX620Q | CMM |
|---|---|---|---|---|
| `yolov8n.axmodel` | 640x384 NV12 | person, bicycle, car, motorcycle, bus, truck, cat, dog | 7.4 ms alone, 11.9 ms beside AI-ISP | 4.9 MB |
| `lpr-spotter-v13b.axmodel` | 416x256 NV12 | licence plates, as oriented boxes | 6.2-6.4 ms for all three plate networks | 6.0 MB for all three |
| `lpr-world-v2-stn.axmodel` | 130x70 Y, U, V | where on a plate's crop its characters are | | |
| `lpr-world-v2-rec.axmodel` + `lpr-world-v2-dec.bin` | 128x64 Y, U, V | the plate's text, and with `lpr-world-v2-region.bin` its country | | |

Measured on a Xiongmai IVG-A6 (AX620Q, MSP V3.0.0, `libax_engine` 2.10.1s), in
majestic.

## Detection

The detector is OpenIPC/xmnpu-models' LeakyReLU fine-tune of Ultralytics' COCO
YOLOv8n, the one every other NPU's firmware ships. It is cut to eight classes
(`models.txt`) and exported without its decode/NMS head (`scripts/export.py`,
xmnpu-models' own). Its outputs are six float32 maps, a 64-channel DFL box map
and a class map per stride (8, 16, 32). Decoding is the camera's job.

It takes the camera's frame as it is: NV12, BT.601 full range, which is what
the AX620E's ISP writes (its streams signal `bt470bg`, `pc` range, and its luma
spans 0-255). Pulsar2 compiles the conversion to RGB into the model
(`config/yolov8n.json`: `src_format` YUV420SP, `csc_mode` FullRange).

## Licence plates

The plate model is lpr-world-v2, the one OpenIPC/sgsnpu-models, svpnpu-models
and nvtnpu-models compile for their NPUs (`lpr-world-v2-onnx` in
`sources.txt`).
- One recognizer covers Russian and Soviet-era, Dutch, German, Belgian,
  French, Polish, Spanish, Italian and Chinese plates, with a 90-glyph
  alphabet and a country head.
- It is a named set (`scripts/lpr_set.py`). `lpr-world-v2.json`, its
  manifest, names its files and holds the alphabet, each country's plate
  formats and the countries' codes. majestic loads the files it names (its
  `lpr.model` setting picks a set).

All three networks run whole on the NPU:
- **Spotter:** takes NV12 the way the detector does. The model's colour
  conversion gives the RGB it was trained on, and its own first layer turns
  that back into Y, U, V.
- **STN and recognizer:** take the crop's Y, U, V bytes packed, and
  normalize them themselves ((x - 128) / 128). Pulsar2 is told the bytes
  are BGR in and out, so it converts nothing.
- **On the camera's CPU:** the recognizer's attention decoder
  (`lpr-world-v2-dec.bin`) and the country head (`lpr-world-v2-region.bin`).

## How they are checked

Pulsar2's simulator (`pulsar2 run`) gives what the NPU gives, **bit for bit**.
On the IVG-A6, all six of the detector's outputs for the same NV12 picture
were equal to the simulator's, run through the camera's own engine
(`libax_engine`) and written out. So the gate
can run here, on a PC, and still be about the camera:
- **`scripts/eval.py`** scores the int8 detector against its FP32 ONNX on
  held-out coco128 pictures.
  - mAP50-95 may drop at most 0.015.
  - At most 5% of the confident detections on either side may go without a
    match on the other.
- **`scripts/lpr_eval.py`** runs the plate networks the way the camera does,
  on synthetic plates pasted into COCO pictures (`scripts/lpr.py`; nobody's
  real plate).
  - The spotter must find what FP32 finds.
  - The recognizer must read the same text where FP32 reads it right.
  - Its features must keep a cosine similarity of at least 0.98.

Each release carries both tables.

## Building

    pip install --require-hashes -r requirements.lock
    bash scripts/build.sh out

The build:
- fetches the pinned sources (`sources.txt`, hash-checked);
- exports the ONNX;
- compiles with Pulsar2 3.3 from its Docker image (`scripts/pulsar2.sh`,
  pinned by digest: Sipeed's `sipeed/pulsar2:3.3`, Axera's 3.3 release,
  whose models the camera's V3.0.0 runtime loads);
- runs both gates;
- writes each model's `<name>.json` (`manifests.json`, `scripts/manifest.py`)
  and `SHA256SUMS`.

Releases are built and published only by the release workflow
(`.github/workflows/release.yml`), so every asset can be traced to the run and
commit that made it.

## Licence

The detector's weights are Ultralytics', AGPL-3.0, and so are the models built
from them. This repository is AGPL-3.0 too (`LICENSE`).
