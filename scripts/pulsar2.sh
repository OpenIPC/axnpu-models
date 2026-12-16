#!/bin/bash
# pulsar2.sh <args...>: Axera's Pulsar2, from its Docker image, on this
# repository's tree (mounted at /data, the working directory).
#
# The image is Pulsar2 3.3 (3cdead5e) as Sipeed publishes it for the MaixCAM2
# (Docker Hub sipeed/pulsar2:3.3), pinned by digest: the release the camera's
# runtime (MSP V3.0.0, libax_engine 2.10.1s) was built beside, and measured
# to load its models. Its compiler checks a licence that is only found when
# it runs as root in the container, so it does; the files it writes are
# handed back to the caller's user.
set -euo pipefail
img=sipeed/pulsar2@sha256:42acb0130117b1a82c186e6a093ecf2e641db4174c39cffa20a4645bf6383ba6
root=$(cd "$(dirname "$0")/.." && pwd)
args=$(printf '%q ' "$@")
docker run --rm -v "$root:/data" -w /data "$img" \
	-c "pulsar2 $args; rc=\$?; chown -R $(id -u):$(id -g) /data/out 2>/dev/null; exit \$rc"
