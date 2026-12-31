import base64
import json
import urllib.error
import urllib.request

import pytest

from k1_race.core import RaceCore
from k1_race.panel import serve
from k1_race.sim import Sim


@pytest.fixture
def rig(track, robot, tmp_path):
    track.save(tmp_path / "track.json")
    core = RaceCore(tmp_path / "track.json", robot, tmp_path / "runs")
    server = serve(core, "127.0.0.1", 0, "비밀")
    sim = Sim(core, 1)
    sim.step()

    def call(method, path, body=None, password="비밀", header=True, raw=None):
        req = urllib.request.Request(f"http://127.0.0.1:{server.server_port}{path}", method=method,
                                     data=raw if raw is not None else json.dumps(body).encode() if body is not None else None)
        if password is not None:
            req.add_header("Authorization", "Basic " + base64.b64encode(f"k1:{password}".encode()).decode())
        if header:
            req.add_header("X-K1-Panel", "1")
        try:
            with urllib.request.urlopen(req, timeout=5) as r:
                data = r.read()
                return r.status, json.loads(data) if r.headers["Content-Type"].startswith("application/json") else data
        except urllib.error.HTTPError as e:
            return e.code, json.loads(e.read())
    yield core, sim, call
    server.shutdown()
    server.server_close()
    core.close()


@pytest.mark.parametrize("password", [None, "", "틀림"])
def test_password_required_everywhere(rig, password):
    _, _, call = rig
    for method, path, body in [("GET", "/", None), ("GET", "/api/state", None), ("PUT", "/api/track", {}),
                               ("POST", "/api/command", {"name": "start"})]:
        assert call(method, path, body, password=password)[0] == 401


def test_other_sites_cannot_command(rig):
    core, sim, call = rig
    assert call("POST", "/api/command", {"name": "start"}, header=False)[0] == 403
    assert sim.step().state == "READY"


def test_start_and_stop(rig):
    _, sim, call = rig
    assert call("POST", "/api/command", {"name": "start"})[0] == 200
    assert sim.step().state == "RACE"
    assert call("POST", "/api/command", {"name": "stop"})[0] == 200
    assert sim.step().state == "SAFE_STOP"
    state = call("GET", "/api/state")[1]
    assert state["state"] == "SAFE_STOP" and all(state["checks"].values())


def test_page_is_served(rig):
    assert "K1 레이스 패널" in rig[2]("GET", "/")[1].decode()


def test_save_track_and_restore(rig):
    core, _, call = rig
    d = call("GET", "/api/track")[1]
    d["speed_sectors"][0]["v_max"] = 0.7
    assert call("PUT", "/api/track", d)[0] == 200
    assert core.track.speed_sectors[0]["v_max"] == 0.7
    name = call("GET", "/api/backups")[1][0]
    assert call("POST", "/api/restore", {"name": name})[0] == 200
    assert core.track.speed_sectors[0]["v_max"] == 1.2


def test_bad_values_are_explained_and_not_saved(rig):
    core, _, call = rig
    d = call("GET", "/api/track")[1]
    d["speed_sectors"][0]["v_max"] = 99
    code, body = call("PUT", "/api/track", d)
    assert code == 400 and "v_max" in body["error"]
    assert core.track.speed_sectors[0]["v_max"] == 1.2


@pytest.mark.parametrize("raw", [b"", b"[]", b"{", b'{"version": NaN}', b"\xff", b"[" * 50000])
def test_garbage_body_is_rejected(rig, raw):
    assert rig[2]("PUT", "/api/track", raw=raw)[0] == 400


def test_race_mode_locks_edits_but_not_stop(rig):
    core, sim, call = rig
    d = call("GET", "/api/track")[1]
    name = {"name": "race_on"}
    assert call("POST", "/api/command", name)[0] == 200
    assert call("PUT", "/api/track", d)[0] == 423
    assert call("POST", "/api/record", {"action": "start"})[0] == 423
    call("POST", "/api/command", {"name": "start"})
    assert sim.step().state == "RACE"
    assert call("POST", "/api/command", {"name": "race_off"})[0] == 400  # 달리는 중에는 못 끈다
    assert call("POST", "/api/command", {"name": "stop"})[0] == 200
    assert sim.step().state == "SAFE_STOP"


def test_race_mode_locks_restore(rig):
    core, _, call = rig
    core.set_track(core.track.to_dict())
    core.set_race_mode(True)
    assert call("POST", "/api/restore", {"name": core.backups()[0]})[0] == 423


@pytest.mark.parametrize("name", ["../track.json", "/etc/passwd", "", None, 3, ["x"]])
def test_restore_only_known_backups(rig, name):
    assert rig[2]("POST", "/api/restore", {"name": name})[0] == 400


def test_empty_password_refused(rig):
    with pytest.raises(ValueError):
        serve(rig[0], "127.0.0.1", 0, "")


def test_bend_sectors_can_be_saved_back(rig):
    core, _, call = rig
    status, parts = call("GET", "/api/bend_sectors")
    assert status == 200 and parts
    data = call("GET", "/api/track")[1]
    data["speed_sectors"] = [{k: v for k, v in p.items() if k != "curve"} for p in parts]
    assert call("PUT", "/api/track", data)[0] == 200 and len(core.track.speed_sectors) == len(parts)
