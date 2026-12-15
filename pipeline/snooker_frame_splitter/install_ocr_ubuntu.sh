#!/usr/bin/env bash
# User-local Tesseract for Ubuntu24.04 amd64; uses the configured apt repositories.
set -euo pipefail
prefix="${1:?Usage: install_ocr_ubuntu.sh /absolute/user-owned/prefix}"
[[ "$prefix" = /* ]] || { echo 'Prefix must be absolute' >&2; exit 2; }
mkdir -p "$prefix/debs" "$prefix/root"
cd "$prefix/debs"
apt-get download fontconfig libpixman-1-0 libxcb-render0 libxcb-shm0 libxrender1 libcairo2 libdatrie1 libgif7 libgraphite2-3 libharfbuzz0b libopenjp2-7 libwebpmux3 liblept5 libthai-data libthai0 libpango-1.0-0 libpangoft2-1.0-0 libpangocairo-1.0-0 libtesseract5 tesseract-ocr-eng tesseract-ocr-osd tesseract-ocr
for package in ./*.deb; do dpkg-deb -x "$package" "$prefix/root"; done
cat > "$prefix/tesseract" <<'WRAPPER'
#!/usr/bin/env bash
set -euo pipefail
SELF_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd -P)"
export LD_LIBRARY_PATH="$SELF_DIR/root/usr/lib/x86_64-linux-gnu${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
export TESSDATA_PREFIX="$SELF_DIR/root/usr/share/tesseract-ocr/5/tessdata"
exec "$SELF_DIR/root/usr/bin/tesseract" "$@"
WRAPPER
chmod +x "$prefix/tesseract"
"$prefix/tesseract" --version
