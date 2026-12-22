#!/bin/bash
# fetch.sh URL FILE [MD5]: download URL to FILE, resuming after each dropped connection until FILE has the size the
# server reports, then check MD5 if given. A complete FILE is left alone.
set -euo pipefail
url=$1 file=$2 md5=${3:-}
size=$(curl -sIL "$url" | tr -d '\r' | awk 'tolower($1) == "content-length:" {n = $2} END {print n}')
[ -n "$size" ] || { echo "no size for $url" >&2; exit 1; }
for attempt in $(seq 1 200); do
  have=$(stat -c %s "$file" 2>/dev/null || echo 0)
  [ "$have" -ge "$size" ] && break
  curl -sS -L -C - -o "$file" "$url" || sleep 2
done
have=$(stat -c %s "$file" 2>/dev/null || echo 0)
[ "$have" -eq "$size" ] || { echo "$file has $have of $size bytes" >&2; exit 1; }
if [ -n "$md5" ] && [ "$(md5sum < "$file" | cut -c1-32)" != "$md5" ]; then
  echo "$file does not match md5 $md5" >&2
  exit 1
fi
