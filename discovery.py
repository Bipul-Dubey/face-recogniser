"""Find cameras on the local network. Nothing is sent outside your network."""
import ipaddress
import re
import socket
import time
import uuid
from concurrent.futures import ThreadPoolExecutor
from urllib.parse import quote, unquote

import cameras  # noqa: F401  (sets RTSP to use TCP before OpenCV opens streams)
import cv2

RTSP_PORTS = (554, 8554)
# Stream paths used by common camera brands, tried in this order.
RTSP_PATHS = (
    "/stream1", "/live", "/h264", "/Streaming/Channels/101", "/cam/realmonitor?channel=1&subtype=0",
    "/live/ch00_0", "/11", "/onvif1", "/videoMain", "/live.sdp", "/video1", "/ch0_0.h264", "/",
)


def local_network():
    """(this computer's address, its /24 network). No packet is sent."""
    sock = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
    try:
        sock.connect(("10.255.255.255", 1))
        ip = sock.getsockname()[0]
    except OSError:
        return None, None
    finally:
        sock.close()
    if ip.startswith("127."):
        return None, None
    return ip, ipaddress.ip_network(ip + "/24", strict=False)


def _scope(text, key):
    match = re.search(rf"onvif://www\.onvif\.org/{key}/([^\s<]+)", text)
    return unquote(match.group(1)).replace("_", " ") if match else ""


def onvif_probe(timeout=3.0):
    """Ask ONVIF cameras to announce themselves. {ip: name}"""
    message = (
        '<?xml version="1.0" encoding="UTF-8"?>'
        '<e:Envelope xmlns:e="http://www.w3.org/2003/05/soap-envelope" '
        'xmlns:w="http://schemas.xmlsoap.org/ws/2004/08/addressing" '
        'xmlns:d="http://schemas.xmlsoap.org/ws/2005/04/discovery" '
        'xmlns:dn="http://www.onvif.org/ver10/network/wsdl">'
        f'<e:Header><w:MessageID>uuid:{uuid.uuid4()}</w:MessageID>'
        '<w:To e:mustUnderstand="true">urn:schemas-xmlsoap-org:ws:2005:04:discovery</w:To>'
        '<w:Action e:mustUnderstand="true">http://schemas.xmlsoap.org/ws/2005/04/discovery/Probe</w:Action>'
        '</e:Header><e:Body><d:Probe><d:Types>dn:NetworkVideoTransmitter</d:Types></d:Probe></e:Body>'
        '</e:Envelope>'
    ).encode()
    found = {}
    sock = socket.socket(socket.AF_INET, socket.SOCK_DGRAM, socket.IPPROTO_UDP)
    try:
        sock.setsockopt(socket.IPPROTO_IP, socket.IP_MULTICAST_TTL, 2)
        sock.settimeout(0.5)
        sock.sendto(message, ("239.255.255.250", 3702))
        end = time.monotonic() + timeout
        while time.monotonic() < end:
            try:
                data, (ip, _) = sock.recvfrom(65535)
            except socket.timeout:
                continue
            text = data.decode(errors="ignore")
            found[ip] = _scope(text, "name") or _scope(text, "hardware")
    except OSError:
        pass
    finally:
        sock.close()
    return found


def _port_open(ip, port, timeout=0.5):
    try:
        with socket.create_connection((ip, port), timeout=timeout):
            return True
    except OSError:
        return False


def scan():
    """Cameras on this network: [{"ip", "port", "name", "onvif"}]. Takes about 5 seconds."""
    me, network = local_network()
    if network is None:
        return []
    with ThreadPoolExecutor(max_workers=1) as pool:
        onvif = pool.submit(onvif_probe)
        hosts = [str(h) for h in network.hosts() if str(h) != me]
        with ThreadPoolExecutor(max_workers=96) as ports_pool:
            checks = list(ports_pool.map(
                lambda host: (host, [p for p in RTSP_PORTS if _port_open(host, p)]), hosts))
        onvif = onvif.result()
    cameras_found = {}
    for host, ports in checks:
        if ports or host in onvif:
            cameras_found[host] = {"ip": host, "port": ports[0] if ports else 554,
                                   "name": onvif.get(host, ""), "onvif": host in onvif}
    for host, name in onvif.items():
        cameras_found.setdefault(host, {"ip": host, "port": 554, "name": name, "onvif": True})
    return sorted(cameras_found.values(), key=lambda c: ipaddress.ip_address(c["ip"]))


def stream_url(ip, port, path="/", user="", password=""):
    auth = f"{quote(user, safe='')}:{quote(password, safe='')}@" if user else ""
    return f"rtsp://{auth}{ip}:{port}{path}"


def find_stream(ip, port, user="", password="", stop=None):
    """Try common stream paths. Returns the first address that gives a picture, or None."""
    for path in RTSP_PATHS:
        if stop is not None and stop.is_set():
            return None
        url = stream_url(ip, port, path, user, password)
        capture = cv2.VideoCapture(url, cv2.CAP_FFMPEG, [
            cv2.CAP_PROP_OPEN_TIMEOUT_MSEC, 4000, cv2.CAP_PROP_READ_TIMEOUT_MSEC, 4000])
        ok = capture.isOpened() and capture.read()[0]
        capture.release()
        if ok:
            return url
    return None
