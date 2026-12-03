#!/bin/sh
# Refresh deploy/ (the hosted bundle) from the source tree.
# deploy/start.sh, deploy/.env and deploy/.gitignore are host-specific and kept.
set -e
cd "$(dirname "$0")/.."
rsync -a --delete --exclude '__pycache__' menu_vision/ deploy/menu_vision/
rsync -a --delete --exclude '__pycache__' library_seed/ deploy/library_seed/
mkdir -p deploy/.streamlit
cp streamlit_app.py requirements.txt deploy/
cp .streamlit/config.toml deploy/.streamlit/config.toml
cp test*.jpg deploy/
echo "deploy/ refreshed: $(ls deploy/menu_vision/*.py | wc -l | tr -d ' ') modules, $(ls deploy/library_seed/*.json 2>/dev/null | wc -l | tr -d ' ') saved menus, $(ls deploy/test*.jpg | wc -l | tr -d ' ') sample photos"
