from __future__ import annotations

import json
import struct
from dataclasses import dataclass
from enum import IntEnum

import numpy as np

VERSION = 2
MAGIC_SENSOR = b"AVPS"    # Unity to Python
MAGIC_COMMAND = b"AVPC"   # Python to Unity

PORT_SESSION, PORT_COMMAND, PORT_BUNDLE, PORT_ORACLE = 5555, 5556, 5557, 5560

# magic, version, type, flags, seq, payload_length, t, x y z yaw pitch roll, speed yaw_rate steering, reserved
HEADER = struct.Struct("<4sHBBIId6d3fI")
COMMAND_HEADER = struct.Struct("<4sHBBI")
# data_timestamp, has message, 3 reserved, object id, stop position
COMMAND_PAYLOAD = struct.Struct("<dB3xId")          # the stop message
SIGN_BLOCK = struct.Struct("<BBxxIdff")               # the sign message: has, kind, 2 reserved, sign id, position, target speed, hold
COMMAND_SIZE = COMMAND_PAYLOAD.size + SIGN_BLOCK.size
BUNDLE_TIMING = struct.Struct("<IB3xqqqd")    # frame id, flags, capture ns, built ns, sent ns, odometer (m)
LIDAR_PREFIX = struct.Struct("<HH")           # rows, cols
CAMERA_PREFIX = struct.Struct("<HHB3x")       # width, height, format, 3 reserved bytes
ORACLE_COUNT = struct.Struct("<I")
ORACLE_DTYPE = np.dtype([("id", "<i4"), ("x", "<f8"), ("y", "<f8"), ("z", "<f8"), ("yaw", "<f8"),
                         ("vx", "<f8"), ("vy", "<f8"), ("length", "<f4"), ("width", "<f4"), ("height", "<f4")])

assert HEADER.size == 88 and COMMAND_HEADER.size == 12 and COMMAND_PAYLOAD.size == 24 and SIGN_BLOCK.size == 24 and BUNDLE_TIMING.size == 40
assert LIDAR_PREFIX.size == 4 and CAMERA_PREFIX.size == 8 and ORACLE_DTYPE.itemsize == 64

HAS_LIDAR, HAS_CAMERA = 1, 2


class MsgType(IntEnum):
    HELLO = 1
    CALIBRATION = 2
    END_OF_RUN = 3
    BUNDLE = 4
    ORACLE = 7


class CmdType(IntEnum):
    READY = 1
    COMMAND = 2
    TELEMETRY = 3


class CameraFormat(IntEnum):
    JPEG = 0
    RAW = 1


SESSION_TYPES = (MsgType.HELLO, MsgType.CALIBRATION, MsgType.END_OF_RUN)


class ProtocolError(ValueError):
    """A message that does not follow the protocol."""


@dataclass(frozen=True)
class Header:
    type: MsgType
    seq: int
    payload_length: int
    t: float                 # capture time (s)
    x: float
    y: float
    z: float
    yaw: float
    pitch: float
    roll: float
    speed: float
    yaw_rate: float
    steering_angle: float

    @property
    def pose(self) -> tuple[float, float, float, float, float, float]:
        return (self.x, self.y, self.z, self.yaw, self.pitch, self.roll)


@dataclass(frozen=True)
class CameraPayload:
    width: int
    height: int
    format: CameraFormat
    data: memoryview


@dataclass(frozen=True)
class Bundle:
    header: Header
    frame_id: int
    capture_ns: int          # Unity clock, same as time.perf_counter_ns() on this machine
    built_ns: int
    sent_ns: int
    odometer: float          # the car's own path length at capture (m)
    lidar: np.ndarray | None             # uint16 (rows, cols) centimetres, read-only view
    camera: CameraPayload | None


@dataclass(frozen=True)
class StopMessage:
    object_id: int
    stop: float          # odometer reading (m) the car must stand still before


class SignKind(IntEnum):
    SPEED_LIMIT = 1
    STOP = 2


@dataclass(frozen=True)
class SignMessage:
    sign_id: int
    kind: SignKind
    position: float      # odometer reading (m) of the rear axle where the reaction must be complete: speed reached / standing still
    target_speed: float  # m/s; 0 for a stop sign
    hold: float          # s to stay stopped after standing still (stop sign only)


@dataclass(frozen=True)
class Command:
    data_timestamp: float                # capture time of the data it is based on (the bundle header's t); a newer command replaces an older one
    message: StopMessage | None = None   # None: nothing threatens the car
    sign: SignMessage | None = None      # None: no sign to react to (a running reaction in the car is not cancelled by this)

# Unity to Python: parsing

def parse_header(msg) -> Header:
    if len(msg) < HEADER.size:
        raise ProtocolError(f"message too short for a header ({len(msg)} bytes)")
    (magic, version, mtype, _flags, seq, plen, t, x, y, z, yaw, pitch, roll,
     speed, yaw_rate, steering, _reserved) = HEADER.unpack_from(msg)
    if magic != MAGIC_SENSOR:
        raise ProtocolError(f"bad magic {magic!r}")
    if version != VERSION:
        raise ProtocolError(f"schema version {version}, expected {VERSION}")
    try:
        mtype = MsgType(mtype)
    except ValueError:
        raise ProtocolError(f"unknown message type {mtype}") from None
    if len(msg) != HEADER.size + plen:
        raise ProtocolError(f"length mismatch: {len(msg)} bytes, header says {HEADER.size + plen}")
    return Header(mtype, seq, plen, t, x, y, z, yaw, pitch, roll, speed, yaw_rate, steering)


def parse_bundle(msg, h: Header | None = None) -> Bundle:
    """Lidar is a numpy view into msg (no copy); the camera data is a memoryview (JPEG bytes or raw RGB)."""
    h = h or parse_header(msg)
    if h.type != MsgType.BUNDLE:
        raise ProtocolError(f"expected BUNDLE, got {h.type.name}")
    if h.payload_length < BUNDLE_TIMING.size:
        raise ProtocolError("BUNDLE payload too short")
    frame_id, flags, capture, built, sent, odometer = BUNDLE_TIMING.unpack_from(msg, HEADER.size)
    pos = HEADER.size + BUNDLE_TIMING.size
    lidar = camera = None
    if flags & HAS_LIDAR:
        if len(msg) < pos + LIDAR_PREFIX.size:
            raise ProtocolError("BUNDLE lidar section too short")
        rows, cols = LIDAR_PREFIX.unpack_from(msg, pos)
        pos += LIDAR_PREFIX.size
        if len(msg) < pos + 2 * rows * cols:
            raise ProtocolError(f"BUNDLE lidar section does not fit {rows} x {cols}")
        lidar = np.frombuffer(msg, dtype="<u2", count=rows * cols, offset=pos).reshape(rows, cols)
        pos += 2 * rows * cols
    if flags & HAS_CAMERA:
        if len(msg) < pos + CAMERA_PREFIX.size:
            raise ProtocolError("BUNDLE camera section too short")
        width, height, fmt = CAMERA_PREFIX.unpack_from(msg, pos)
        pos += CAMERA_PREFIX.size
        try:
            fmt = CameraFormat(fmt)
        except ValueError:
            raise ProtocolError(f"unknown camera format {fmt}") from None
        data = memoryview(msg)[pos:]
        if fmt == CameraFormat.RAW and len(data) != width * height * 3:
            raise ProtocolError(f"raw image of {len(data)} bytes does not fit {width} x {height}")
        camera = CameraPayload(width, height, fmt, data)
    elif pos != len(msg):
        raise ProtocolError("BUNDLE has trailing bytes")
    return Bundle(h, frame_id, capture, built, sent, odometer, lidar, camera)


def camera_to_rgb(cam: CameraPayload) -> np.ndarray:
    """Decodes to an RGB uint8 array (height, width, 3), top row first. JPEG needs OpenCV."""
    if cam.format == CameraFormat.RAW:
        return np.frombuffer(cam.data, dtype=np.uint8).reshape(cam.height, cam.width, 3)
    import cv2
    bgr = cv2.imdecode(np.frombuffer(cam.data, dtype=np.uint8), cv2.IMREAD_COLOR)
    if bgr is None or bgr.shape[:2] != (cam.height, cam.width):
        raise ProtocolError("JPEG decode failed or the size does not match the header")
    return cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)


def parse_session(msg) -> tuple[Header, dict]:
    """HELLO, CALIBRATION or END_OF_RUN: the header and the decoded JSON payload."""
    h = parse_header(msg)
    if h.type not in SESSION_TYPES:
        raise ProtocolError(f"{h.type.name} is not a session message")
    try:
        data = json.loads(bytes(memoryview(msg)[HEADER.size:]).decode("utf-8"))
    except (UnicodeDecodeError, json.JSONDecodeError) as e:
        raise ProtocolError(f"bad JSON payload: {e}") from None
    if not isinstance(data, dict):
        raise ProtocolError("JSON payload must be an object")
    return h, data


def parse_oracle(msg) -> tuple[Header, np.ndarray]:
    """Oracle mode only. Returns the header and a structured array with one row per object."""
    h = parse_header(msg)
    if h.type != MsgType.ORACLE:
        raise ProtocolError(f"expected ORACLE, got {h.type.name}")
    if h.payload_length < ORACLE_COUNT.size:
        raise ProtocolError("ORACLE payload too short")
    (n,) = ORACLE_COUNT.unpack_from(msg, HEADER.size)
    if h.payload_length != ORACLE_COUNT.size + n * ORACLE_DTYPE.itemsize:
        raise ProtocolError(f"ORACLE payload {h.payload_length} bytes does not fit {n} objects")
    return h, np.frombuffer(msg, dtype=ORACLE_DTYPE, count=n, offset=HEADER.size + ORACLE_COUNT.size)

# Python to Unity: building and parsing

def json_payload(obj: dict) -> bytes:
    return json.dumps(obj, separators=(",", ":")).encode("utf-8")


def build_ready(run_dir: str | None = None) -> bytes:
    payload = json_payload({"run_dir": run_dir}) if run_dir else b""
    return COMMAND_HEADER.pack(MAGIC_COMMAND, VERSION, int(CmdType.READY), 0, len(payload)) + payload


def build_command(c: Command) -> bytes:
    m = c.message
    g = c.sign
    payload = COMMAND_PAYLOAD.pack(c.data_timestamp, 1 if m else 0, m.object_id if m else 0, m.stop if m else 0.0)
    payload += SIGN_BLOCK.pack(1 if g else 0, int(g.kind) if g else 0, g.sign_id if g else 0, g.position if g else 0.0,
                               g.target_speed if g else 0.0, g.hold if g else 0.0)
    return COMMAND_HEADER.pack(MAGIC_COMMAND, VERSION, int(CmdType.COMMAND), 0, len(payload)) + payload


def build_telemetry(obj: dict) -> bytes:
    payload = json_payload(obj)
    return COMMAND_HEADER.pack(MAGIC_COMMAND, VERSION, int(CmdType.TELEMETRY), 0, len(payload)) + payload


def parse_command_message(msg) -> tuple[CmdType, object]:
    """For tests and a fake Unity: READY gives None, COMMAND a Command, TELEMETRY a dict."""
    if len(msg) < COMMAND_HEADER.size:
        raise ProtocolError("message too short for a command header")
    magic, version, ctype, _reserved, plen = COMMAND_HEADER.unpack_from(msg)
    if magic != MAGIC_COMMAND:
        raise ProtocolError(f"bad magic {magic!r}")
    if version != VERSION:
        raise ProtocolError(f"schema version {version}, expected {VERSION}")
    if len(msg) != COMMAND_HEADER.size + plen:
        raise ProtocolError("length mismatch")
    try:
        ctype = CmdType(ctype)
    except ValueError:
        raise ProtocolError(f"unknown command message type {ctype}") from None
    if ctype == CmdType.READY:
        if plen == 0:
            return ctype, None
        try:
            return ctype, json.loads(bytes(memoryview(msg)[COMMAND_HEADER.size:]).decode("utf-8"))
        except (UnicodeDecodeError, json.JSONDecodeError) as e:
            raise ProtocolError(f"bad JSON payload: {e}") from None
    if ctype == CmdType.COMMAND:
        if plen != COMMAND_SIZE:
            raise ProtocolError("COMMAND payload has the wrong size")
        ts, has, oid, stop = COMMAND_PAYLOAD.unpack_from(msg, COMMAND_HEADER.size)
        hs, kind, sid, pos, tv, hold = SIGN_BLOCK.unpack_from(msg, COMMAND_HEADER.size + COMMAND_PAYLOAD.size)
        return ctype, Command(ts, StopMessage(oid, stop) if has else None,
                              SignMessage(sid, SignKind(kind), pos, tv, hold) if hs else None)
    try:
        return ctype, json.loads(bytes(memoryview(msg)[COMMAND_HEADER.size:]).decode("utf-8"))
    except (UnicodeDecodeError, json.JSONDecodeError) as e:
        raise ProtocolError(f"bad JSON payload: {e}") from None