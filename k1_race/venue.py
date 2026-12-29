"""시험용 경기장. 굴곡진 땅, 양쪽 가드레일, 콘, 주변 건물과 나무. 학습과는 별개다.

실제 대회장 도면이 아니다. 트랙 모양, 폭, 주변 구조물은 모두 임의로 정했다.
"""
import math

import mujoco
import numpy as np

from .track import Track, build_centerline

SIZE = (64.0, 48.0)      # 땅 크기 [m]
CELL = 0.1
RAIL_AT, RAIL_HEIGHT = 2.25, 0.6
CORNERS = [(-20, -12), (-8, -14), (4, -10), (15, -14), (23, -7), (20, 3), (10, 4), (6, 11), (-4, 13), (-9, 5),
           (-17, 9), (-25, 3)]
CONES = [(14, 0.6), (30, -0.7), (47, 0.2), (68, -0.5), (84, 0.8), (101, 0.0)]  # (s, d)


def track():
    """모서리 점을 매끄럽게 이은 한 바퀴."""
    ring = np.array(CORNERS, float)
    n = len(ring)
    pts = []
    for i in range(n):  # Catmull-Rom
        a, b, c, d = (ring[(i + k) % n] for k in (-1, 0, 1, 2))
        t = np.linspace(0, 1, 40, endpoint=False)[:, None]
        pts.append(0.5 * (2 * b + (c - a) * t + (2 * a - 5 * b + 4 * c - d) * t**2 + (3 * b - a - 3 * c + d) * t**3))
    out = Track.new(build_centerline(np.vstack(pts)), 2.0, 2.0)
    out.speed_sectors[0]["v_max"] = 1.0
    out.overtake_sectors[0]["allow"] = True
    return out


def cones():
    t = track()
    return [(*map(float, t.to_xy(s, d)), 0.2) for s, d in CONES]


class Ground:
    """완만한 언덕(약 ±25cm)에 잔 요철을 더한 땅."""

    def __init__(self, bump=0.05, seed=0):
        nx, ny = int(SIZE[0] / CELL) + 1, int(SIZE[1] / CELL) + 1
        self.x, self.y = np.linspace(-SIZE[0] / 2, SIZE[0] / 2, nx), np.linspace(-SIZE[1] / 2, SIZE[1] / 2, ny)
        x, y = np.meshgrid(self.x, self.y)
        self.z = 0.13 * np.sin(x / 4.1 + 0.7) * np.cos(y / 5.3) + 0.12 * np.sin((x + 1.6 * y) / 6.7 + 2)
        noise = np.random.default_rng(seed).standard_normal(self.z.shape)
        kernel = np.exp(-0.5 * (np.arange(-6, 7) / 2.0) ** 2)
        for axis in (0, 1):
            noise = np.apply_along_axis(np.convolve, axis, noise, kernel, "same")
        low, high = np.percentile(noise, [1, 99])
        self.z += bump * (np.clip((noise - low) / (high - low), 0, 1) - 0.5)

    def height(self, x, y):
        i = np.clip(np.rint((np.asarray(y) + SIZE[1] / 2) / CELL).astype(int), 0, len(self.y) - 1)
        j = np.clip(np.rint((np.asarray(x) + SIZE[0] / 2) / CELL).astype(int), 0, len(self.x) - 1)
        return self.z[i, j]

    def add(self, spec):
        low, high = float(self.z.min()), float(self.z.max())
        spec.add_hfield(name="venue", nrow=len(self.y), ncol=len(self.x),
                        size=[SIZE[0] / 2, SIZE[1] / 2, high - low, 0.2],
                        userdata=((self.z - low) / (high - low)).ravel().tolist())
        floor = spec.geom("floor")
        floor.type, floor.hfieldname, floor.pos = mujoco.mjtGeom.mjGEOM_HFIELD, "venue", [0, 0, low]
        floor.material, floor.rgba = "", [.86, .89, .93, 1]


def build(spec, bump=0.05, seed=0):
    """K1(venue=build)이 부른다. 땅을 돌려준다."""
    ground = Ground(bump, seed)
    ground.add(spec)
    world, line = spec.worldbody, track()
    box, cylinder = mujoco.mjtGeom.mjGEOM_BOX, mujoco.mjtGeom.mjGEOM_CYLINDER
    n = round(line.length)
    s = np.arange(n + 1) * line.length / n
    for side in (1, -1):
        pts = line.to_xy(s, side * RAIL_AT)
        for k, (a, b) in enumerate(zip(pts, pts[1:])):
            mid, yaw = (a + b) / 2, math.atan2(*(b - a)[::-1])
            world.add_geom(name=f"rail{side}_{k}", type=box, pos=[*mid, ground.height(*mid) + RAIL_HEIGHT / 2],
                           size=[math.dist(a, b) / 2 + 0.03, 0.04, RAIL_HEIGHT / 2],
                           quat=[math.cos(yaw / 2), 0, 0, math.sin(yaw / 2)],
                           rgba=[.85, .12, .12, 1] if k % 4 < 2 else [.95, .95, .95, 1])
    for x, y, w, d, h in ((-24, 20, 7, 2.5, 5), (0, 21, 10, 2, 3.5), (22, 18, 5, 4, 6), (28, -19, 3, 3, 4),
                          (-2, -21, 8, 1.5, 3), (-27, -18, 3, 4, 7), (-15, 0.5, 1.5, 1, 2.2), (12, -3, 2, 1, 2.5)):
        world.add_geom(type=box, pos=[x, y, h / 2 - 0.3], size=[w / 2, d / 2, h / 2], rgba=[.45, .5, .56, 1])
    rng = np.random.default_rng(seed + 1)
    for _ in range(40):  # 나무. 트랙과 겹치지 않는 자리에만
        x, y = rng.uniform(-30, 30), rng.uniform(-22, 22)
        if abs(line.project((x, y))[1]) > 4:
            world.add_geom(type=cylinder, pos=[x, y, 1.6], size=[rng.uniform(.1, .22), 2, 0], rgba=[.35, .24, .15, 1])
    return ground
