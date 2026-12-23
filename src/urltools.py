"""Chuẩn hóa và tách URL. CHỈ xử lý chuỗi, không bao giờ mở kết nối tới URL."""
import re
from functools import lru_cache

import tldextract

# suffix_list_urls=() -> chỉ dùng danh sách PSL đóng gói sẵn, không tải gì từ mạng.
_EXTRACT = tldextract.TLDExtract(suffix_list_urls=(), cache_dir=None)

_SCHEME = re.compile(r"^https?://", re.I)
_WWW = re.compile(r"^www\.", re.I)
_AUTH = re.compile(r"^([^/?#]*)(.*)$", re.S)
_CTRL = re.compile("[\x00-\x1f\x7f-\x9f�]")
_IP = re.compile(r"^\d{1,3}(?:\.\d{1,3}){3}$")
_HOST = re.compile(r"^[\w\-.]+\.[\w\-]{2,}$")


def normalize_url(url: str) -> str:
    """Bỏ scheme, 'www.', '/' cuối; lowercase host. Kèm gỡ dấu vết escape của nguồn."""
    u = str(url).strip()
    if len(u) >= 2 and u[0] == u[-1] and u[0] in "'\"":
        u = u[1:-1].strip()
    u = u.replace("\\%", "%").replace("&amp;", "&")
    u = _WWW.sub("", _SCHEME.sub("", u)).rstrip("/")
    host, rest = _AUTH.match(u).groups()
    return host.lower() + rest


def split_url(norm: str):
    """URL đã chuẩn hóa -> (host, port, path, query)."""
    auth, rest = _AUTH.match(norm).groups()
    auth = auth.rsplit("@", 1)[-1]
    host, _, port = auth.partition(":")
    rest = rest.split("#", 1)[0]
    path, _, query = rest.partition("?")
    return host.rstrip("."), port, path, query


def is_ip(host: str) -> bool:
    return bool(_IP.match(host))


def is_valid(norm: str) -> bool:
    if not norm or _CTRL.search(norm):
        return False
    host = split_url(norm)[0]
    return is_ip(host) or bool(_HOST.match(host))


@lru_cache(maxsize=500_000)
def host_parts(host: str):
    """host -> (subdomain, registered_domain, tld). IP: domain = chính IP, tld = 'ip'."""
    if is_ip(host):
        return "", host, "ip"
    e = _EXTRACT(host)
    if not e.suffix or not e.domain:
        return "", host, "none"
    return e.subdomain, f"{e.domain}.{e.suffix}", e.suffix


def registered_domain(norm: str) -> str:
    return host_parts(split_url(norm)[0])[1]
