#!/bin/bash
# pack_round_v1.sh -- keep a round's important outputs on the workstation, and zip a copy to send.
#
#   bash pack_round_v1.sh <ROUND_NAME> <file or glob> [<file or glob> ...]
#
# Run from ~/Base/JAMSTEC/muroto/study2_tomo.  Globs must be QUOTED so this script expands them.
# 1. checks every pattern, prints OK / MISSING (a missing pattern does not stop the run)
# 2. copies the files to  keep/<ROUND_NAME>_<stamp>/   (kept on the workstation, never overwritten)
# 3. writes MANIFEST.txt there (size + md5 of every file, plus the MISSING list)
# 4. zips that folder to   send/<ROUND_NAME>_<stamp>.zip   -> this zip is what you send
cd ~/Base/JAMSTEC/muroto/study2_tomo || exit 1
[ $# -ge 2 ] || { echo "usage: bash pack_round_v1.sh ROUND_NAME 'pattern' ['pattern' ...]"; exit 1; }
ROUND="$1"; shift
STAMP=$(date +%Y%m%d_%H%M)
KEEP="keep/${ROUND}_${STAMP}"
mkdir -p "$KEEP" send
missing=()
echo "---- checking files ----"
for pat in "$@"; do
    found=0
    for f in $pat; do
        if [ -f "$f" ]; then
            cp -p "$f" "$KEEP/"
            found=1
        fi
    done
    if [ $found -eq 1 ]; then echo "OK      $pat"; else echo "MISSING $pat"; missing+=("$pat"); fi
done
{
    echo "round   $ROUND"
    echo "packed  $(date '+%Y-%m-%d %H:%M:%S')  on $(hostname)"
    echo
    echo "files:"
    (cd "$KEEP" && for f in *; do [ "$f" = MANIFEST.txt ] && continue; printf '%12s  %s  %s\n' "$(stat -c %s "$f")" "$(md5sum "$f" | cut -c1-32)" "$f"; done)
    echo
    echo "missing patterns: ${#missing[@]}"
    for p in "${missing[@]}"; do echo "  $p"; done
} > "$KEEP/MANIFEST.txt"
(cd keep && zip -q -r "../send/${ROUND}_${STAMP}.zip" "${ROUND}_${STAMP}")
echo
echo "kept on workstation : $KEEP/"
echo "send this file      : send/${ROUND}_${STAMP}.zip  ($(du -h "send/${ROUND}_${STAMP}.zip" | cut -f1))"
echo
cat "$KEEP/MANIFEST.txt"
