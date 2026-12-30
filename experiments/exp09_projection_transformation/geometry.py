"""Physical line coordinates at transverse closest approach to scanner origin."""
import cupy as cp
import numpy as np

from motion import transform_endpoints
from ..exp01_motion_modeling.run import rigid


def line_coordinates(a, b):
    d = b - a
    angle = cp.arctan2(d[:, 1], d[:, 0])
    theta = angle % cp.pi
    u = cp.stack((cp.cos(theta), cp.sin(theta)), axis=1)
    n = cp.stack((-u[:, 1], u[:, 0]), axis=1)
    transverse = cp.sum(d[:, :2] * u, axis=1)
    slope = d[:, 2] / transverse
    midpoint = (a + b) * .5
    radial = cp.sum(midpoint[:, :2] * n, axis=1)
    z = midpoint[:, 2] - slope * cp.sum(midpoint[:, :2] * u, axis=1)
    return cp.stack((theta, radial, z, slope), axis=1)


def endpoints(q, half_length=450):
    theta, radial, z, slope = q.T
    u = cp.stack((cp.cos(theta), cp.sin(theta), slope), axis=1)
    p = cp.stack((-radial * cp.sin(theta), radial * cp.cos(theta), z), axis=1)
    return tuple(cp.ascontiguousarray(a, dtype=cp.float32) for a in (p-half_length*u, p+half_length*u))


def inverse(end, pose, center):
    matrix = np.linalg.inv(rigid(pose, center).matrix())
    return tuple(transform_endpoints(a, matrix) for a in end)


def plucker(a, b):
    d = b-a
    d /= cp.linalg.norm(d, axis=1)[:, None]
    return d, cp.cross(a, d)


def checks(end, poses, center, stage):
    d, m = plucker(*end)
    q = line_coordinates(*end)
    reverse = line_coordinates(*end[::-1])
    for name, pose in poses.items():
        matrix = np.linalg.inv(rigid(pose, center).matrix())
        rotation = cp.asarray(matrix[:3, :3])
        translation = cp.asarray(matrix[:3, 3])
        direct = inverse(end, pose, center)
        dp, mp = plucker(*direct)
        rotated = d@rotation.T
        move = m@rotation.T + cp.cross(translation, rotated)
        rebuilt = endpoints(line_coordinates(*direct))
        rd, rm = plucker(*rebuilt)
        dot = cp.sum(dp*rd, axis=1)
        sign = cp.where(dot[:, None] >= 0, 1, -1)
        moment_mm = float(cp.max(cp.abs(rm*sign-mp)))
        direction = float(cp.max(cp.abs(rd*sign-dp)))
        plucker_mm = float(cp.max(cp.abs(move-mp)))
        # Compare the same undirected line across the seam by its Cartesian moment.
        reverse_end = endpoints(reverse)
        sd, sm = plucker(*reverse_end)
        reversal = float(cp.max(cp.abs(sm*cp.sign(cp.sum(sd*d,axis=1))[:,None]-m)))
        assert max(moment_mm, plucker_mm, reversal) < .002
        assert direction < 2e-5
        yield dict(stage=stage,pose=name,n=len(d),roundtrip_moment_mm=moment_mm,
                   roundtrip_direction_error=direction,plucker_moment_mm=plucker_mm,
                   reversal_moment_mm=reversal,seam_sample=int(cp.sum((q[:,0]<.02)|(q[:,0]>cp.pi-.02))))
