#!/bin/sh
# Fetch (and keep seeding) each round's checkpoint by BitTorrent into DIR, for build/crowd_worker's torrent folder
# (docs/crowd_training.md "Sharing checkpoints by torrent"). A shell script because the worker, in tern, can't start
# processes. Needs aria2c (BitTorrent with web seeds: the coordinator itself seeds over HTTP).
#
#   sh crowd/torrent_fetch.sh http://HOST:8765 runs/crowd_torrents [poll_seconds]
#
# Each new round starts an aria2c that downloads crowd_ckpt_R.txt and seeds it; the one from two rounds back is
# stopped. The worker checks each file's SHA-256 against the coordinator's, so a bad peer can't plant a checkpoint.
SERVER=${1:?usage: torrent_fetch.sh SERVER DIR [poll_seconds]}
DIR=${2:?usage: torrent_fetch.sh SERVER DIR [poll_seconds]}
POLL=${3:-2}
command -v aria2c >/dev/null || { echo "torrent_fetch: needs aria2c (apt install aria2 / brew install aria2)"; exit 1; }
mkdir -p "$DIR"
last=-1
cur=""
prev=""
trap 'kill $cur $prev 2>/dev/null; exit 0' INT TERM
while true; do
  st=$(curl -fsS "$SERVER/api/status" 2>/dev/null) || { sleep "$POLL"; continue; }
  r=$(printf '%s' "$st" | grep -o '"checkpoints": \[{"round": [0-9]*' | grep -o '[0-9]*$')
  if [ -n "$r" ] && [ "$r" != "$last" ]; then
    curl -fsS -o "$DIR/crowd_ckpt_$r.torrent" "$SERVER/torrent/$r" || { sleep "$POLL"; continue; }
    aria2c --dir="$DIR" --seed-time=60 --file-allocation=none --console-log-level=warn --summary-interval=0 \
      --bt-enable-lpd=true --allow-overwrite=true "$DIR/crowd_ckpt_$r.torrent" > "$DIR/aria2c_$r.log" 2>&1 &
    [ -n "$prev" ] && kill "$prev" 2>/dev/null   # keep seeding the last two rounds only
    prev=$cur
    cur=$!
    echo "torrent_fetch: round $r"
    last=$r
  fi
  sleep "$POLL"
done
