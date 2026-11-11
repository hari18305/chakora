"""FGProps against a small in-process stand-in for FlightGear's property server.

The stand-in speaks the data-mode protocol as the client assumes it: CRLF lines,
`get` answers the bare value, `set` and `run` answer nothing.
"""

import socket
import socketserver
import threading

import pytest

from chakora.sim.fg_props import AircraftState, FGProps, FGPropsError, format_value


class FakeFG(socketserver.ThreadingTCPServer):
    allow_reuse_address = True
    daemon_threads = True

    def __init__(self):
        super().__init__(("127.0.0.1", 0), FakeHandler)
        self.props: dict[str, str] = {}
        self.lines: list[str] = []
        self.data_mode = False
        self.silent = False  # when True, never answer a get


class FakeHandler(socketserver.StreamRequestHandler):
    def handle(self):
        srv: FakeFG = self.server
        for raw in self.rfile:
            line = raw.decode().rstrip("\r\n")
            srv.lines.append(line)
            cmd, _, rest = line.partition(" ")
            if cmd == "data":
                srv.data_mode = True
            elif cmd == "get" and not srv.silent:
                value = srv.props.get(rest, "")
                reply = value if srv.data_mode else f"{rest} = '{value}' (string)"
                self.wfile.write(reply.encode() + b"\r\n")
            elif cmd == "set":
                path, _, value = rest.partition(" ")
                srv.props[path] = value
            elif cmd == "quit":
                return


@pytest.fixture
def server():
    srv = FakeFG()
    threading.Thread(target=srv.serve_forever, kwargs={"poll_interval": 0.01}, daemon=True).start()
    yield srv
    srv.shutdown()
    srv.server_close()


@pytest.fixture
def fg(server):
    with FGProps(port=server.server_address[1], timeout_s=1.0) as client:
        yield client


def test_connect_switches_to_data_mode(server, fg):
    fg.get("/sim/anything")  # round trip, so the server has processed "data"
    assert server.lines[0] == "data"
    assert server.data_mode


def test_set_then_get_round_trips(fg):
    fg.set("/position/altitude-ft", 1500.25)
    assert fg.get_float("/position/altitude-ft") == 1500.25


def test_floats_keep_full_precision(fg):
    lat = 8.493149757385254
    fg.set("/position/latitude-deg", lat)
    assert fg.get_float("/position/latitude-deg") == lat


def test_bools_are_written_as_true_false(server, fg):
    fg.set("/sim/freeze/master", True)
    assert fg.get_bool("/sim/freeze/master")
    assert server.props["/sim/freeze/master"] == "true"
    fg.set("/sim/freeze/master", False)
    assert not fg.get_bool("/sim/freeze/master")


def test_missing_property_reads_empty_and_is_not_a_number(fg):
    assert fg.get("/no/such/prop") == ""
    with pytest.raises(FGPropsError, match="not a number"):
        fg.get_float("/no/such/prop")


def test_many_gets_stay_in_step(fg):
    for i in range(50):
        fg.set(f"/test/p{i}", i)
    assert [fg.get(f"/test/p{i}") for i in range(50)] == [str(i) for i in range(50)]


def test_freeze_sets_master_and_clock(server, fg):
    fg.freeze(True)
    fg.get("/x")
    assert server.props["/sim/freeze/master"] == "true"
    assert server.props["/sim/freeze/clock"] == "true"


def test_place_then_read_state(server, fg):
    server.props["/sim/time/elapsed-sec"] = "12.5"
    fg.place_aircraft(lat_deg=8.51, lon_deg=76.89, alt_ft=1500.0, heading_deg=136.0, pitch_deg=-2.0, roll_deg=5.0)
    state = fg.read_state()
    assert state == AircraftState(lat_deg=8.51, lon_deg=76.89, alt_ft=1500.0, roll_deg=5.0,
                                  pitch_deg=-2.0, heading_deg=136.0, t_sim=12.5)
    assert state.alt_m == pytest.approx(457.2)


def test_run_sends_command_with_arguments(server, fg):
    fg.run("screen-capture")
    fg.run("timeofday", timeofday="midnight")
    fg.get("/x")
    assert "run screen-capture" in server.lines
    assert "run timeofday timeofday=midnight" in server.lines


@pytest.mark.parametrize("path", ["relative/path", "/has space", "/has\nnewline", ""])
def test_bad_paths_are_rejected_before_sending(server, fg, path):
    with pytest.raises(ValueError):
        fg.get(path)
    with pytest.raises(ValueError):
        fg.set(path, 1)


def test_value_with_line_break_is_rejected(fg):
    with pytest.raises(ValueError):
        fg.set("/sim/description", "two\nlines")


def test_format_value():
    assert format_value(True) == "true"
    assert format_value(3) == "3"
    assert format_value(0.1) == "0.1"
    assert format_value("midnight") == "midnight"


def test_timeout_when_server_never_answers(server):
    server.silent = True
    with FGProps(port=server.server_address[1], timeout_s=0.2) as client:
        with pytest.raises(FGPropsError, match="no answer"):
            client.get("/position/altitude-ft")


def test_connection_refused_gives_a_helpful_error():
    with socket.socket() as s:  # find a port with nothing listening
        s.bind(("127.0.0.1", 0))
        port = s.getsockname()[1]
    with pytest.raises(FGPropsError, match="--telnet"):
        FGProps(port=port, timeout_s=0.5).connect()


def test_use_before_connect_fails_cleanly():
    with pytest.raises(FGPropsError, match="not connected"):
        FGProps().get("/position/altitude-ft")


def test_get_many_answers_in_order_in_one_round_trip(server, fg):
    for i in range(5):
        fg.set(f"/batch/p{i}", i * 1.5)
    fg.get("/x")  # sets get no reply, so do one round trip to know the server has processed them
    before = len(server.lines)
    assert fg.get_many([f"/batch/p{i}" for i in range(5)]) == ["0.0", "1.5", "3.0", "4.5", "6.0"]
    assert server.lines[before:] == [f"get /batch/p{i}" for i in range(5)]
    assert fg.get("/batch/p2") == "3.0"  # the stream is still in step afterwards


def test_get_many_checks_every_path_before_sending(server, fg):
    fg.get("/x")
    before = len(server.lines)
    with pytest.raises(ValueError):
        fg.get_many(["/ok", "not/absolute"])
    fg.get("/x")
    assert server.lines[before:] == ["get /x"]
