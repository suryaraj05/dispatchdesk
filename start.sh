#!/bin/sh
# One Render web service: legacy ERP on localhost:8001, DispatchDesk on $PORT.
set -e
python -m uvicorn legacy_erp.main:app --host 127.0.0.1 --port 8001 &
i=0
while [ "$i" -lt 40 ]; do
  if python -c "import urllib.request; urllib.request.urlopen('http://127.0.0.1:8001/health', timeout=1)"; then
    break
  fi
  i=$((i + 1))
  sleep 0.25
done
python -c "import urllib.request; urllib.request.urlopen('http://127.0.0.1:8001/health', timeout=2)"
exec uvicorn core.server:app --host 0.0.0.0 --port "${PORT:-8080}"
