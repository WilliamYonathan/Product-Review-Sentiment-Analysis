"""Pasang model dari GitHub Release satu kali, dengan checksum dan ekstraksi aman."""
import hashlib
import json
import os
import shutil
import tempfile
import urllib.parse
import urllib.request
import zipfile
from pathlib import Path


def safe_extract(archive, directory):
    root = Path(directory).resolve()
    with zipfile.ZipFile(archive) as zipped:
        if sum(item.file_size for item in zipped.infolist()) > 3 * 1024**3:
            raise ValueError('Bundle model melebihi ukuran yang didukung.')
        for item in zipped.infolist():
            destination = (root / item.filename).resolve()
            if not destination.is_relative_to(root):
                raise ValueError('Path dalam bundle tidak valid.')
            if (item.external_attr >> 16) & 0o170000 == 0o120000:
                raise ValueError('Symlink tidak diperbolehkan dalam bundle.')
        zipped.extractall(root)


def ensure_bundle(app_root, config_override=None):
    app_root = Path(app_root)
    explicit = os.environ.get('FASHION_BUNDLE_DIR')
    if explicit:
        return Path(explicit)
    local = app_root / 'artifacts'
    if (local/'manifest.json').is_file():
        return local
    config = config_override or json.loads((app_root/'deployment.json').read_text(encoding='utf-8'))
    url, checksum = config.get('model_bundle_url','').strip(), config.get('model_bundle_sha256','').strip().lower()
    if not url:
        return local
    parsed = urllib.parse.urlparse(url)
    if parsed.scheme != 'https' or parsed.hostname != 'github.com' or '/releases/download/' not in parsed.path:
        raise ValueError('Gunakan URL HTTPS asset GitHub Release publik.')
    if len(checksum) != 64 or any(c not in '0123456789abcdef' for c in checksum):
        raise ValueError('Isi SHA256 bundle dari hasil ekspor.')
    cached = Path(tempfile.gettempdir())/'ulasan-fashion-models'/checksum
    if (cached/'manifest.json').is_file():
        return cached
    cached.parent.mkdir(parents=True,exist_ok=True)
    with tempfile.TemporaryDirectory(prefix='download-',dir=cached.parent) as temp:
        archive = Path(temp)/'bundle.zip'
        request = urllib.request.Request(url,headers={'User-Agent':'UlasanFashion/1.0'})
        digest, total = hashlib.sha256(), 0
        with urllib.request.urlopen(request,timeout=60) as response, archive.open('wb') as output:
            while chunk := response.read(1024*1024):
                total += len(chunk)
                if total > 2 * 1024**3:
                    raise ValueError('Unduhan bundle terlalu besar.')
                digest.update(chunk)
                output.write(chunk)
        if digest.hexdigest() != checksum:
            raise ValueError('Checksum bundle tidak cocok. Periksa URL dan SHA256 hasil ekspor.')
        stage = Path(temp)/'models'
        stage.mkdir()
        safe_extract(archive,stage)
        if not (stage/'manifest.json').is_file():
            raise ValueError('manifest.json tidak ditemukan di root ZIP bundle.')
        # Lakukan sekali di cache Streamlit; sesi lain menggunakan hasil yang sama.
        stage.rename(cached)
    return cached
