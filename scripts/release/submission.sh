#!/usr/bin/env bash
# Build the submission upload: the code, the results of each model, and the corpus.
#
# Usage:
#   bash scripts/release/submission.sh
#
# Environment:
#   OUT        directory the upload is written to, holding RUN.md (default dist/submission)
#   RELEASE    directory holding the release corpus archives (default dist/release)
#   REF        git revision to package (default HEAD)

set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "$SCRIPT_DIR/../.." && pwd)"
cd "$REPO_ROOT"

OUT="$(realpath -m "${OUT:-dist/submission}")"
RELEASE="$(realpath -m "${RELEASE:-dist/release}")"
REF="${REF:-HEAD}"
LIMIT=$((50 * 1000 * 1000))

[ -f "$OUT/RUN.md" ] || { echo "ERROR: $OUT/RUN.md missing" >&2; exit 2; }
for name in corpus.tar.gz corpus-redraws.tar.gz; do
    [ -f "$RELEASE/$name" ] || { echo "ERROR: $RELEASE/$name missing" >&2; exit 2; }
done
(cd "$RELEASE" && grep -E ' \./corpus(-redraws)?\.tar\.gz$' SHA256SUMS | sha256sum -c --quiet)

STAGE="$(mktemp -d)"
trap 'rm -rf "$STAGE"' EXIT
git archive "$REF" | tar -x -C "$STAGE"
cp "$OUT/RUN.md" "$STAGE/RUN.md"
MTIME="$(git log -1 --format=%cI "$REF")"

pack() {
    local archive="$1" list="$2"
    tar -C "$STAGE" -cf - --sort=name --owner=0 --group=0 --numeric-owner \
        --mtime="$MTIME" -T "$list" | gzip -9n > "$OUT/$archive"
    echo "$archive: $(wc -l < "$list") files"
}

LISTS="$STAGE/.lists"
mkdir -p "$LISTS"
(cd "$STAGE" && find data -type f ! -name '*.log' ! -name 'train.jsonl' \
    ! -path data/README.md ! -path data/LICENSE | sort) > "$LISTS/results"
cp "$LISTS/results" "$LISTS/shared"

mapfile -t MODELS < <(PYTHONPATH="$REPO_ROOT/src" python3 -m fsr.models.registry --list |
    grep -v '_pooler$')
for model in "${MODELS[@]}"; do
    grep -F "$model" "$LISTS/shared" > "$LISTS/$model" || true
    grep -vF "$model" "$LISTS/shared" > "$LISTS/rest" || true
    mv "$LISTS/rest" "$LISTS/shared"
done

(cd "$STAGE" && find . -path ./data -prune -o -path ./.lists -prune -o -type f -print |
    sed 's|^\./||' | sort) > "$LISTS/code"
printf '%s\n' data/README.md data/LICENSE >> "$LISTS/code"
cat "$LISTS/shared" >> "$LISTS/code"

rm -f "$OUT"/*.tar.gz
pack code.tar.gz "$LISTS/code"
for model in "${MODELS[@]}"; do
    pack "results-$model.tar.gz" "$LISTS/$model"
done
cp "$RELEASE/corpus.tar.gz" "$RELEASE/corpus-redraws.tar.gz" "$OUT/"

COUNT=0
for file in "$OUT"/*; do
    COUNT=$((COUNT + 1))
    if [ "$(stat -c %s "$file")" -gt "$LIMIT" ]; then
        echo "ERROR: $(basename "$file") is over 50 MB" >&2
        exit 1
    fi
done
[ "$COUNT" -le 20 ] || { echo "ERROR: $COUNT files, the limit is 20" >&2; exit 1; }

echo "packaged $REF ($(git rev-parse --short "$REF")): $COUNT files in $OUT"
ls -lh "$OUT"
