import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from make_cert import lan_ips

ips = lan_ips()
print(ips[0] if ips else "127.0.0.1")
