"""Absolute trajectory error of a body trajectory against the EuRoC ground truth.

    python evaluate_ate.py --gt <state_groundtruth_estimate0/data.csv> --est <traj.txt>
                           [--times <images.txt>] [--label NAME] [--json OUT]

<traj.txt>: "# timestamp tx ty tz qx qy qz qw" (spline.txt of optimize_continuous_time or
trajectory.txt of optimize_discrete_time; the body frame B is the IMU frame, as in the ground truth).
If --times is given (id timestamp name per line, e.g. right_images.txt), the estimate and the ground
truth are interpolated at those camera timestamps, as in the paper (Sec. IV); otherwise the estimate
timestamps are used. Ground truth is interpolated at the evaluation times (linear position, slerp).

Prints ATE_P (RMSE of the position error, m) and ATE_R (RMSE of the rotation angle, deg) with three
alignments of the estimate to the ground truth: none (the estimate is already in the world frame of
the simulated GPS), SE3 (Umeyama, rigid) and Sim3 (Umeyama with scale).
Python 2.7 / 3 compatible, needs only numpy.
"""
from __future__ import print_function

import argparse
import json

import numpy as np


def quat_to_rot(q):
    """q = [qx, qy, qz, qw] (N x 4) -> N x 3 x 3."""
    q = q / np.linalg.norm(q, axis=1)[:, None]
    x, y, z, w = q[:, 0], q[:, 1], q[:, 2], q[:, 3]
    rot = np.empty((q.shape[0], 3, 3))
    rot[:, 0, 0] = 1 - 2 * (y * y + z * z)
    rot[:, 0, 1] = 2 * (x * y - z * w)
    rot[:, 0, 2] = 2 * (x * z + y * w)
    rot[:, 1, 0] = 2 * (x * y + z * w)
    rot[:, 1, 1] = 1 - 2 * (x * x + z * z)
    rot[:, 1, 2] = 2 * (y * z - x * w)
    rot[:, 2, 0] = 2 * (x * z - y * w)
    rot[:, 2, 1] = 2 * (y * z + x * w)
    rot[:, 2, 2] = 1 - 2 * (x * x + y * y)
    return rot


def slerp(q0, q1, alpha):
    """Row-wise slerp between unit quaternions [qx, qy, qz, qw]."""
    dot = np.sum(q0 * q1, axis=1)
    q1 = np.where(dot[:, None] < 0, -q1, q1)
    dot = np.abs(dot)
    out = np.empty_like(q0)
    lin = dot > 0.9995
    out[lin] = q0[lin] + alpha[lin, None] * (q1[lin] - q0[lin])
    nl = ~lin
    theta = np.arccos(np.clip(dot[nl], -1.0, 1.0))
    s0 = np.sin((1 - alpha[nl]) * theta) / np.sin(theta)
    s1 = np.sin(alpha[nl] * theta) / np.sin(theta)
    out[nl] = s0[:, None] * q0[nl] + s1[:, None] * q1[nl]
    return out / np.linalg.norm(out, axis=1)[:, None]


def interpolate(ts, pos, quat, t_query):
    idx = np.searchsorted(ts, t_query) - 1
    idx = np.clip(idx, 0, len(ts) - 2)
    alpha = (t_query - ts[idx]) / (ts[idx + 1] - ts[idx])
    p = pos[idx] + alpha[:, None] * (pos[idx + 1] - pos[idx])
    q = slerp(quat[idx], quat[idx + 1], alpha)
    return p, q


def umeyama(model, data, with_scale):
    """Find s, R, t minimising sum ||model_i - (s R data_i + t)||^2."""
    mu_m = model.mean(axis=0)
    mu_d = data.mean(axis=0)
    mc = model - mu_m
    dc = data - mu_d
    cov = np.dot(mc.T, dc) / model.shape[0]
    u, d, vt = np.linalg.svd(cov)
    s_mat = np.eye(3)
    if np.linalg.det(u) * np.linalg.det(vt) < 0:
        s_mat[2, 2] = -1
    rot = np.dot(np.dot(u, s_mat), vt)
    scale = 1.0
    if with_scale:
        var_d = np.mean(np.sum(dc ** 2, axis=1))
        scale = np.trace(np.dot(np.diag(d), s_mat)) / var_d
    trans = mu_m - scale * np.dot(rot, mu_d)
    return scale, rot, trans


def errors(p_gt, r_gt, p_est, r_est, scale, rot, trans):
    p_al = scale * np.dot(p_est, rot.T) + trans
    r_al = np.einsum('ij,njk->nik', rot, r_est)
    ate_p = np.sqrt(np.mean(np.sum((p_al - p_gt) ** 2, axis=1)))
    r_err = np.einsum('nji,njk->nik', r_gt, r_al)
    cos_a = np.clip((np.trace(r_err, axis1=1, axis2=2) - 1.0) / 2.0, -1.0, 1.0)
    ang = np.degrees(np.arccos(cos_a))
    ate_r = np.sqrt(np.mean(ang ** 2))
    return ate_p, ate_r


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--gt', required=True)
    parser.add_argument('--est', required=True)
    parser.add_argument('--times', default='')
    parser.add_argument('--label', default='estimate')
    parser.add_argument('--json', default='')
    args = parser.parse_args()

    gt = np.genfromtxt(args.gt, delimiter=',', comments='#')
    gt_t = gt[:, 0] * 1e-9
    gt_p = gt[:, 1:4]
    gt_q = np.column_stack((gt[:, 5:8], gt[:, 4]))  # csv is qw qx qy qz

    est = np.loadtxt(args.est)
    order = np.argsort(est[:, 0])
    est = est[order]
    est_t, est_p, est_q = est[:, 0], est[:, 1:4], est[:, 4:8]

    if args.times:
        t_query = np.loadtxt(args.times, usecols=(1,))
    else:
        t_query = est_t
    lo = max(est_t[0], gt_t[0])
    hi = min(est_t[-1], gt_t[-1])
    t_query = t_query[(t_query >= lo) & (t_query <= hi)]

    if args.times:
        p_e, q_e = interpolate(est_t, est_p, est_q, t_query)
    else:
        p_e, q_e = est_p[(est_t >= lo) & (est_t <= hi)], est_q[(est_t >= lo) & (est_t <= hi)]
    p_g, q_g = interpolate(gt_t, gt_p, gt_q, t_query)
    r_e = quat_to_rot(q_e)
    r_g = quat_to_rot(q_g)

    result = {'label': args.label, 'n_poses': int(len(t_query)),
              'duration_s': float(t_query[-1] - t_query[0])}
    result['none'] = errors(p_g, r_g, p_e, r_e, 1.0, np.eye(3), np.zeros(3))
    s, rot, tr = umeyama(p_g, p_e, False)
    result['se3'] = errors(p_g, r_g, p_e, r_e, s, rot, tr)
    s, rot, tr = umeyama(p_g, p_e, True)
    result['sim3'] = errors(p_g, r_g, p_e, r_e, s, rot, tr)
    result['sim3_scale'] = float(s)

    print('[eval] %s: %d poses over %.1f s' % (args.label, result['n_poses'], result['duration_s']))
    for key in ('none', 'se3', 'sim3'):
        print('[eval] %s align=%-4s ATE_P = %.4f m  ATE_R = %.3f deg'
              % (args.label, key, result[key][0], result[key][1]))
    if args.json:
        with open(args.json, 'w') as f:
            json.dump(result, f, indent=1)


if __name__ == '__main__':
    main()
