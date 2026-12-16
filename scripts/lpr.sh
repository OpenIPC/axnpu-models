#!/bin/bash
# lpr.sh <out> <cache>: the licence-plate networks of the plate model set in
# sources.txt, compiled by Pulsar2 for the AX620E and checked against FP32 in
# its simulator (lpr_eval.py). Leaves the set in <out> under its own names.
set -euo pipefail
export OMP_NUM_THREADS=${OMP_NUM_THREADS:-1} OPENBLAS_NUM_THREADS=${OPENBLAS_NUM_THREADS:-1}
src=$(cd "$(dirname "$0")/.." && pwd)
out=$(readlink -f "$1") cache=$(readlink -f "$2")
n_cal=${LPR_CAL:-300} n_eval=${LPR_EVAL:-300}
mkdir -p "$out/onnx"
tar -xzf "$cache/lpr-world-v2-onnx.tar.gz" -C "$out/onnx"
python3 "$src/scripts/lpr_set.py" in "$out"

unzip -qo -j -d "$cache" "$cache/dejavu-fonts-ttf-2.37.zip" \
	'dejavu-fonts-ttf-2.37/ttf/DejaVuSansCondensed-Bold.ttf'
font=$cache/DejaVuSansCondensed-Bold.ttf coco=$cache/coco128/images/train2017
rm -rf "${out:?}/lpr"
python3 "$src/scripts/lpr_cal.py" "$coco" "$font" "$out" "$out/lpr/cal" "$n_cal" 1
python3 "$src/scripts/lpr_cal.py" "$coco" "$font" "$out" "$out/lpr/eval" "$n_eval" 2
python3 "$src/scripts/lpr_sets.py" cal "$out"

rel=${out#"$src"/}
for n in spotter stn rec; do
	sed "s#out/#$rel/#" "$src/config/lpr_$n.json" > "$out/lpr/lpr_$n.json"
	"$src/scripts/pulsar2.sh" build --input "$rel/onnx/lpr_$n.onnx" --config "$rel/lpr/lpr_$n.json" \
		--output_dir "$rel/lpr/build/$n" --output_name "lpr_$n.axmodel" > "$out/lpr/build-$n.log" 2>&1 ||
		{ tail -20 "$out/lpr/build-$n.log"; exit 1; }
	cp "$out/lpr/build/$n/lpr_$n.axmodel" "$out/lpr_$n.axmodel"
done

sim() {
	"$src/scripts/pulsar2.sh" run --model "$rel/lpr_$1.axmodel" --input_dir "$rel/lpr/sim/$1/in" \
		--output_dir "$rel/lpr/sim/$1/out" --list "$rel/lpr/sim/$1/list.txt" > /dev/null 2>&1
}
python3 "$src/scripts/lpr_sets.py" sim "$out" spotter && sim spotter
python3 "$src/scripts/lpr_sets.py" sim "$out" stn && sim stn
python3 "$src/scripts/lpr_eval.py" rects "$out"
python3 "$src/scripts/lpr_sets.py" sim "$out" rec "$out/lpr/eval/rec_q" && sim rec
python3 "$src/scripts/lpr_eval.py" report "$out"
python3 "$src/scripts/lpr_set.py" out "$out" .axmodel
