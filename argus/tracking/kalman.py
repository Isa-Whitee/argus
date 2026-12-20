"""kalman filter so boxes don't jitter and we can guess where a car goes next.

state x = [cx, cy, a, h, vx, vy, va, vh] (center, aspect w/h, height, and their rates), P = how unsure we are.
predict: x' = F x, P' = F P F^T + Q. update: K = P' H^T S^-1, x = x' + K (z - H x').
big K -> trust the detection, small K -> trust the physics. if the object is hidden we just keep predicting.
noise scales with box height (same weights as bytetrack).
"""

from __future__ import annotations

import numpy as np

STD_POS = 1 / 20     # as a fraction of box height
STD_VEL = 1 / 160    # same, per frame


def xyxy_to_xyah(b) -> np.ndarray:
    x1, y1, x2, y2 = b
    w, h = x2 - x1, y2 - y1
    return np.array([x1 + w / 2, y1 + h / 2, w / max(h, 1e-6), h], float)


def xyah_to_xyxy(m) -> np.ndarray:
    cx, cy, a, h = m[:4]
    w = a * h
    return np.array([cx - w / 2, cy - h / 2, cx + w / 2, cy + h / 2], float)


class KalmanBoxFilter:
    def __init__(self, box_xyxy) -> None:
        z = xyxy_to_xyah(box_xyxy)
        self.x = np.r_[z, np.zeros(4)]
        h = z[3]
        std = [2 * STD_POS * h, 2 * STD_POS * h, 1e-2, 2 * STD_POS * h,
               10 * STD_VEL * h, 10 * STD_VEL * h, 1e-5, 10 * STD_VEL * h]
        self.P = np.diag(np.square(std))
        self._H = np.eye(4, 8)

    def predict(self, dt: float = 1.0) -> None:
        """step forward dt frames (fractional if frames got dropped)."""
        F = np.eye(8)
        F[:4, 4:] = np.eye(4) * dt
        h = self.x[3]
        q = [STD_POS * h, STD_POS * h, 1e-2, STD_POS * h, STD_VEL * h, STD_VEL * h, 1e-5, STD_VEL * h]
        Q = np.diag(np.square(q)) * max(dt, 1e-3)
        self.x = F @ self.x
        self.P = F @ self.P @ F.T + Q

    def update(self, box_xyxy) -> None:
        z = xyxy_to_xyah(box_xyxy)
        h = self.x[3]
        R = np.diag(np.square([STD_POS * h, STD_POS * h, 1e-1, STD_POS * h]))
        H = self._H
        S = H @ self.P @ H.T + R
        K = np.linalg.solve(S, H @ self.P).T    # P H^T S^-1 without actually inverting S
        self.x = self.x + K @ (z - H @ self.x)
        self.P = (np.eye(8) - K @ H) @ self.P

    @property
    def box(self) -> np.ndarray:
        return xyah_to_xyxy(self.x)

    @property
    def velocity(self) -> tuple[float, float]:
        """center velocity in px per frame."""
        return float(self.x[4]), float(self.x[5])
