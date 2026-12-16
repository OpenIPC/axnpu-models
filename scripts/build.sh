#!/bin/bash
# build.sh [out]: every model in models.txt and the plate set in sources.txt,
# from their pinned sources, compiled by Pulsar2 for the AX620E and checked
# against FP32 in its simulator. Fails if a model fails its check.
#
# CAL_IMAGES (24) pictures calibrate the detector and EVAL_IMAGES (all the
# rest of coco128) check it; LPR_CAL and LPR_EVAL synthetic plates (300 each)
# do the same for the plate networks. Pulsar2 runs from its Docker image
# (scripts/pulsar2.sh), which needs `out` inside this tree.
set -euo pipefail
src=$(cd "$(dirname "$0")/.." && pwd)
out=$(readlink -f "${1:-$src/out}")
case "$out/" in "$src"/*) ;; *) echo "build.sh: $out is not inside $src"; exit 1 ;; esac
rel=${out#"$src"/}
cache=$src/.cache cal=${CAL_IMAGES:-24} n_eval=${EVAL_IMAGES:-0}
rm -rf "${out:?}/onnx" "${out:?}/images" "${out:?}/lpr" "${out:?}/build" "$out"/*.axmodel "$out"/*.json \
	"$out"/*.bin "$out/eval.md" "$out/lpr_eval.md" "$out/failed" "$out/SHA256SUMS"
mkdir -p "$cache" "$out/onnx" "$out/images/cal" "$out/images/eval"

bash "$src/scripts/fetch.sh" "$src/sources.txt" "$cache"
[ -d "$cache/coco128" ] || unzip -qo -d "$cache" "$cache/coco128.zip"
imgs=$(ls "$cache"/coco128/images/train2017/*.jpg | sort)
echo "$imgs" | head -n "$cal" | xargs -I{} cp {} "$out/images/cal/"
if [ "$n_eval" -gt 0 ]; then
	echo "$imgs" | tail -n +"$((cal + 1))" | head -n "$n_eval" | xargs -I{} cp {} "$out/images/eval/"
else
	echo "$imgs" | tail -n +"$((cal + 1))" | xargs -I{} cp {} "$out/images/eval/"
fi
(cd "$out/images/cal" && tar -cf ../cal.tar ./*.jpg)

{
	echo "| model | images | FP32 mAP50 / 50-95 | int8 mAP50 / 50-95 | unmatched at score 0.5, IoU 0.6 | |"
	echo "|---|---|---|---|---|---|"
} > "$out/eval.md"
grep -v '^#' "$src/models.txt" | while read -r name weights h w keep coco; do
	[ -n "$name" ] || continue
	python3 "$src/scripts/export.py" "$cache/$weights" "$h" "$w" "$keep" "$out/onnx/$name.onnx"
	python3 - "$src/config/$name.json" "$rel/images/cal.tar" "$cal" > "$out/images/$name.json" <<'PY'
import json, sys
c = json.load(open(sys.argv[1]))
for i in c["quant"]["input_configs"]:
    i["calibration_dataset"], i["calibration_size"] = sys.argv[2], int(sys.argv[3])
print(json.dumps(c, indent=2))
PY
	"$src/scripts/pulsar2.sh" build --input "$rel/onnx/$name.onnx" --config "$rel/images/$name.json" \
		--output_dir "$rel/build/$name" --output_name "$name.axmodel" > "$out/build-$name.log" 2>&1 ||
		{ tail -20 "$out/build-$name.log"; exit 1; }
	cp "$out/build/$name/$name.axmodel" "$out/$name.axmodel"
	python3 "$src/scripts/eval.py" "$out/onnx/$name.onnx" "$out/$name.axmodel" "$out/images/eval" \
		"$cache/coco128/labels/train2017" "$out/eval.md" "$coco" || echo "$name" >> "$out/failed"
done
cat "$out/eval.md"
[ ! -s "$out/failed" ] || { echo "failed the int8 check: $(cat "$out/failed")"; exit 1; }
bash "$src/scripts/lpr.sh" "$out" "$cache"
python3 "$src/scripts/manifest.py" "$out"
cd "$out" && sha256sum ./*.axmodel ./*.bin ./*.json | sed 's# \./# #' > SHA256SUMS && cat SHA256SUMS
