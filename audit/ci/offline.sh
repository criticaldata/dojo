#!/usr/bin/env bash
# Linux CI only. Provision dependencies before entering the isolated namespace.
set -euo pipefail
python_bin=$(command -v python)
if unshare -Urn true 2>/dev/null; then
  isolate=(unshare -Urn)
else
  # Drop privileges before invoking any repository or Python code.
  isolate=(sudo -n /usr/bin/unshare --net /usr/bin/setpriv
    --reuid="$(id -u)" --regid="$(id -g)" --clear-groups --no-new-privs)
  "${isolate[@]}" /usr/bin/true || { echo "Network isolation unavailable"; exit 1; }
fi
exec "${isolate[@]}" /usr/bin/env HOME="$HOME" PATH="$PATH" LD_LIBRARY_PATH="${LD_LIBRARY_PATH:-}" /bin/bash -eu -c '
  ip -br addr
  "$1" - <<PY
import errno, socket
if [name for _, name in socket.if_nameindex()] != ["lo"]:
    raise SystemExit("Unexpected network interface")
with socket.socket() as sock:
    if sock.connect_ex(("192.0.2.1", 443)) != errno.ENETUNREACH:
        raise SystemExit("Network isolation check failed")
print("Only loopback present, ENETUNREACH")
PY
  exec "$@"
' offline "$python_bin" "$@"
