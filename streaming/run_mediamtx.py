"""Start MediaMTX with private, temporary configuration and no inherited overrides."""
import os
import re
import subprocess
import sys
import tempfile
from ipaddress import IPv4Address, IPv4Network
from pathlib import Path
from string import Template


def render(env):
    ip = IPv4Address(env["TRACKX_LAN_IP"])
    if not any(ip in IPv4Network(net) for net in ("10.0.0.0/8", "192.168.0.0/16", "172.16.0.0/12")):
        raise ValueError("Use a private LAN IPv4 address")
    passwords = [env[f"TRACKX_{role}_PASSWORD"] for role in ("PUBLISH", "READ")]
    if len(set(passwords)) != 2 or not all(re.fullmatch("[a-zA-Z0-9]{32,128}", p) for p in passwords):
        raise ValueError("Use distinct 32-128 character alphanumeric passwords")
    template = Path(__file__).with_name("mediamtx.yml.template").read_text(encoding="ascii")
    return Template(template).substitute(env)


if __name__ == "__main__":
    binary = Path(sys.argv[1]).resolve(strict=True)
    config = render(os.environ)
    child_env = {k: v for k, v in os.environ.items()
                 if not k.upper().startswith(("MTX_", "RTSP_", "TRACKX_"))}
    with tempfile.TemporaryDirectory(prefix="trackx-") as directory:
        path = Path(directory) / "mediamtx.yml"
        path.write_text(config, encoding="ascii")
        raise SystemExit(subprocess.call([str(binary), str(path)], cwd=directory, env=child_env))
