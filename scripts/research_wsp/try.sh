#!/bin/sh
# try NAME SPEC [SPLIT]: write the edited checkpoint runs/wsp/ckpt/NAME and score it on the split (default dev)
cd "$(dirname "$0")/../.." || exit 1
NAME=$1
SPEC=$2
SPLIT=${3:-dev}
uv run python scripts/research_wsp/edits.py --spec "$SPEC" --out runs/wsp/ckpt/$NAME || exit 1
uv run python scripts/research_wsp/multiturn.py runs/wsp/ckpt/$NAME/step_03973 --split $SPLIT --out runs/wsp/res/${NAME}_$SPLIT.json > runs/wsp/res/${NAME}_$SPLIT.log 2>&1
echo "$NAME $SPEC $(tail -1 runs/wsp/res/${NAME}_$SPLIT.log)" >> runs/wsp/res/budget.log
tail -1 runs/wsp/res/${NAME}_$SPLIT.log
