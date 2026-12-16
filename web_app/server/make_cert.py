"""Generate a local CA + server certificate for LAN HTTPS (phone camera needs HTTPS)."""
from __future__ import annotations

import ipaddress
import socket
from datetime import datetime, timedelta, timezone
from pathlib import Path

from cryptography import x509
from cryptography.hazmat.primitives import hashes, serialization
from cryptography.hazmat.primitives.asymmetric import rsa
from cryptography.x509.oid import ExtendedKeyUsageOID, NameOID

ROOT = Path(__file__).resolve().parent.parent
CERTS = ROOT / "certs"


def lan_ips():
    """Return candidate IPv4 addresses, default-route interface first."""
    ordered = []
    try:
        s = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
        s.connect(("8.8.8.8", 80))
        ordered.append(s.getsockname()[0])
        s.close()
    except OSError:
        pass
    try:
        for info in socket.getaddrinfo(socket.gethostname(), None, socket.AF_INET):
            ip = info[4][0]
            if not ip.startswith("127.") and ip not in ordered:
                ordered.append(ip)
    except OSError:
        pass
    return ordered


def main(force: bool = False):
    CERTS.mkdir(exist_ok=True)
    ca_key_p = CERTS / "ca.key"
    ca_crt_p = CERTS / "ca.crt"
    srv_key_p = CERTS / "server.key"
    srv_crt_p = CERTS / "server.crt"
    if srv_crt_p.exists() and srv_key_p.exists() and ca_crt_p.exists() and not force:
        print(f"[cert] exists: {srv_crt_p}")
        print(f"[cert] CA:     {ca_crt_p}")
        print("[cert] LAN IP:", ", ".join(lan_ips()))
        return

    now = datetime.now(timezone.utc)
    # CA
    ca_key = rsa.generate_private_key(public_exponent=65537, key_size=2048)
    ca_name = x509.Name([x509.NameAttribute(NameOID.COMMON_NAME, "Acupoint Vision Local CA")])
    ca_cert = (
        x509.CertificateBuilder()
        .subject_name(ca_name)
        .issuer_name(ca_name)
        .public_key(ca_key.public_key())
        .serial_number(x509.random_serial_number())
        .not_valid_before(now - timedelta(days=1))
        .not_valid_after(now + timedelta(days=3650))
        .add_extension(x509.BasicConstraints(ca=True, path_length=None), critical=True)
        .add_extension(x509.KeyUsage(
            digital_signature=True, content_commitment=False, key_encipherment=False,
            data_encipherment=False, key_agreement=False, key_cert_sign=True,
            crl_sign=True, encipher_only=False, decipher_only=False), critical=True)
        .sign(ca_key, hashes.SHA256())
    )

    # server cert
    srv_key = rsa.generate_private_key(public_exponent=65537, key_size=2048)
    host = socket.gethostname()
    sans = [x509.DNSName("localhost"), x509.DNSName(host)]
    ip_list = ["127.0.0.1", "::1"] + lan_ips()
    for ip in ip_list:
        try:
            sans.append(x509.IPAddress(ipaddress.ip_address(ip)))
        except ValueError:
            pass
    srv_name = x509.Name([x509.NameAttribute(NameOID.COMMON_NAME, f"Acupoint Vision ({ip_list[-1] if ip_list else 'local'})")])
    srv_cert = (
        x509.CertificateBuilder()
        .subject_name(srv_name)
        .issuer_name(ca_name)
        .public_key(srv_key.public_key())
        .serial_number(x509.random_serial_number())
        .not_valid_before(now - timedelta(days=1))
        .not_valid_after(now + timedelta(days=800))
        .add_extension(x509.BasicConstraints(ca=False, path_length=None), critical=True)
        .add_extension(x509.KeyUsage(
            digital_signature=True, content_commitment=False, key_encipherment=True,
            data_encipherment=False, key_agreement=False, key_cert_sign=False,
            crl_sign=False, encipher_only=False, decipher_only=False), critical=True)
        .add_extension(x509.ExtendedKeyUsage([ExtendedKeyUsageOID.SERVER_AUTH]), critical=False)
        .add_extension(x509.SubjectAlternativeName(sans), critical=False)
        .sign(ca_key, hashes.SHA256())
    )

    def dump_key(key, path):
        path.write_bytes(key.private_bytes(
            serialization.Encoding.PEM, serialization.PrivateFormat.TraditionalOpenSSL,
            serialization.NoEncryption()))

    dump_key(ca_key, ca_key_p)
    dump_key(srv_key, srv_key_p)
    ca_crt_p.write_bytes(ca_cert.public_bytes(serialization.Encoding.PEM))
    srv_crt_p.write_bytes(srv_cert.public_bytes(serialization.Encoding.PEM))
    print("[cert] generated:")
    print("  ", ca_crt_p)
    print("  ", srv_crt_p)
    print("  ", srv_key_p)
    print("[cert] LAN IP:", ", ".join(lan_ips()))


if __name__ == "__main__":
    import sys
    main("--force" in sys.argv)
