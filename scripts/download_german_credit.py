"""Download the original UCI data with a timeout and record its provenance."""
from datetime import datetime, timezone
from hashlib import sha256
from pathlib import Path
from urllib.request import urlopen
import json

URL = 'https://archive.ics.uci.edu/ml/machine-learning-databases/statlog/german/german.data'
ROOT = Path(__file__).resolve().parents[1]
try:
    with urlopen(URL, timeout=30) as response:
        data = response.read()
    if len(data.splitlines()) != 1000:
        raise ValueError('Unexpected record count in downloaded data')
except Exception as exc:
    raise SystemExit(f'Download failed: {exc}. When online, rerun this script; offline place the original german.data in data/raw/ and document provenance.') from exc
path = ROOT / 'data/raw/german.data'
path.parent.mkdir(parents=True, exist_ok=True)
path.write_bytes(data)
metadata = {'url': URL, 'retrieved_utc': datetime.now(timezone.utc).isoformat(), 'sha256': sha256(data).hexdigest(), 'license': 'CC BY 4.0', 'attribution': 'Hofmann, H. (1994). Statlog (German Credit Data). UCI Machine Learning Repository. https://doi.org/10.24432/C5NC77'}
(ROOT / 'data/provenance.json').write_text(json.dumps(metadata, indent=2)+'\n')
print(json.dumps(metadata, indent=2))
