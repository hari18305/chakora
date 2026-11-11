"""Client for FlightGear's property server (the "telnet" protocol).

Start FlightGear with `--props=socket,bi,100,,5401,tcp`, then:

    with FGProps() as fg:
        fg.freeze(True)
        fg.place_aircraft(lat_deg=8.51, lon_deg=76.89, alt_ft=1500, heading_deg=136)
        state = fg.read_state()

The third field is how often FlightGear polls the socket, in Hz. The `--telnet=5401`
shorthand polls at 5 Hz, which makes every round trip take about 0.4 s; at 100 Hz it
takes about 0.04 s.

The connection is switched to the server's "data" mode, where `get` answers
with the bare value on one line and `set` answers nothing. Lines end in CRLF.
Python 3.13 removed telnetlib, so this talks over a plain socket.
"""

from __future__ import annotations

import socket
from dataclasses import dataclass

DEFAULT_PORT = 5401

# Property paths for the true aircraft state. Heading is TRUE, not magnetic.
STATE_PROPS = {
    "lat_deg": "/position/latitude-deg",
    "lon_deg": "/position/longitude-deg",
    "alt_ft": "/position/altitude-ft",
    "roll_deg": "/orientation/roll-deg",
    "pitch_deg": "/orientation/pitch-deg",
    "heading_deg": "/orientation/heading-deg",
    "t_sim": "/sim/time/elapsed-sec",
}


class FGPropsError(RuntimeError):
    """The property server could not be reached or gave an unusable answer."""


@dataclass(frozen=True)
class AircraftState:
    """True aircraft state as FlightGear reports it (feet and degrees, as published)."""

    lat_deg: float
    lon_deg: float
    alt_ft: float
    roll_deg: float
    pitch_deg: float
    heading_deg: float
    t_sim: float

    @property
    def alt_m(self) -> float:
        return self.alt_ft * 0.3048


def format_value(value: object) -> str:
    """Render a Python value the way the property server expects it."""
    if isinstance(value, bool):
        return "true" if value else "false"
    if isinstance(value, float):
        return repr(value)  # shortest string that round-trips exactly
    text = str(value)
    if "\n" in text or "\r" in text:
        raise ValueError("property values cannot contain line breaks")
    return text


class FGProps:
    """A connection to a running FlightGear property server."""

    def __init__(self, host: str = "127.0.0.1", port: int = DEFAULT_PORT, timeout_s: float = 5.0):
        self.host = host
        self.port = port
        self.timeout_s = timeout_s
        self._sock: socket.socket | None = None
        self._buf = b""

    # --- connection ---------------------------------------------------------

    def connect(self) -> FGProps:
        try:
            self._sock = socket.create_connection((self.host, self.port), timeout=self.timeout_s)
        except OSError as e:
            raise FGPropsError(
                f"cannot reach FlightGear at {self.host}:{self.port} "
                f"(is it running with --telnet={self.port}?): {e}"
            ) from e
        self._buf = b""
        self._send("data")
        return self

    def close(self) -> None:
        if self._sock is not None:
            try:
                self._send("quit")
            except FGPropsError:
                pass
            self._sock.close()
            self._sock = None

    def __enter__(self) -> FGProps:
        return self.connect()

    def __exit__(self, *exc) -> None:
        self.close()

    def _send(self, line: str) -> None:
        if self._sock is None:
            raise FGPropsError("not connected")
        try:
            self._sock.sendall(line.encode("utf-8") + b"\r\n")
        except OSError as e:
            raise FGPropsError(f"send failed: {e}") from e

    def _read_line(self) -> str:
        if self._sock is None:
            raise FGPropsError("not connected")
        while b"\n" not in self._buf:
            try:
                chunk = self._sock.recv(4096)
            except TimeoutError as e:
                raise FGPropsError(f"no answer from FlightGear within {self.timeout_s} s") from e
            except OSError as e:
                raise FGPropsError(f"receive failed: {e}") from e
            if not chunk:
                raise FGPropsError("FlightGear closed the connection")
            self._buf += chunk
        line, _, self._buf = self._buf.partition(b"\n")
        return line.rstrip(b"\r").decode("utf-8", errors="replace")

    # --- properties ---------------------------------------------------------

    @staticmethod
    def _check_path(path: str) -> None:
        if not path.startswith("/") or any(c.isspace() for c in path):
            raise ValueError(f"property path must be absolute with no whitespace: {path!r}")

    def get(self, path: str) -> str:
        """Read a property as text. A property that does not exist reads as ''."""
        self._check_path(path)
        self._send(f"get {path}")
        return self._read_line()

    def get_many(self, paths: list[str]) -> list[str]:
        """Read several properties in one round trip.

        The server polls its socket only a few times a second (5 Hz for --telnet), and answers
        everything waiting in one poll, so sending the requests together costs one poll, not one each.
        """
        for path in paths:
            self._check_path(path)
        if self._sock is None:
            raise FGPropsError("not connected")
        try:
            self._sock.sendall("".join(f"get {p}\r\n" for p in paths).encode("utf-8"))
        except OSError as e:
            raise FGPropsError(f"send failed: {e}") from e
        return [self._read_line() for _ in paths]

    @staticmethod
    def _to_float(path: str, text: str) -> float:
        try:
            return float(text)
        except ValueError as e:
            raise FGPropsError(f"{path} is not a number: {text!r}") from e

    def get_float(self, path: str) -> float:
        return self._to_float(path, self.get(path))

    def get_bool(self, path: str) -> bool:
        return self.get(path).strip().lower() in ("true", "1")

    def set(self, path: str, value: object) -> None:
        """Write a property. The server sends no acknowledgement in data mode."""
        self._check_path(path)
        self._send(f"set {path} {format_value(value)}")

    def run(self, command: str, **args: object) -> None:
        """Run an fgcommand, e.g. run("screen-capture"). No acknowledgement in data mode."""
        parts = [command] + [f"{k}={format_value(v)}" for k, v in args.items()]
        self._send("run " + " ".join(parts))

    # --- aircraft helpers ---------------------------------------------------

    def read_state(self) -> AircraftState:
        values = self.get_many(list(STATE_PROPS.values()))
        return AircraftState(**{
            name: self._to_float(path, text) for (name, path), text in zip(STATE_PROPS.items(), values, strict=True)
        })

    def freeze(self, frozen: bool = True) -> None:
        """Stop or resume the flight dynamics and the sim clock."""
        self.set("/sim/freeze/master", frozen)
        self.set("/sim/freeze/clock", frozen)

    def place_aircraft(
        self,
        lat_deg: float,
        lon_deg: float,
        alt_ft: float,
        heading_deg: float,
        pitch_deg: float = 0.0,
        roll_deg: float = 0.0,
    ) -> None:
        """Set position and attitude. Freeze the sim first or the dynamics will move it."""
        self.set("/position/latitude-deg", float(lat_deg))
        self.set("/position/longitude-deg", float(lon_deg))
        self.set("/position/altitude-ft", float(alt_ft))
        self.set("/orientation/heading-deg", float(heading_deg))
        self.set("/orientation/pitch-deg", float(pitch_deg))
        self.set("/orientation/roll-deg", float(roll_deg))
