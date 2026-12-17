"""Synthetic equidistant fisheye distortion and rectification for MuJoCo frames."""
import math

import cv2
import numpy as np


class FisheyeCameraPipeline:
    def __init__(
        self,
        width,
        height,
        horizontal_fov_degrees=160.0,
        rectified_horizontal_fov_degrees=100.0,
    ):
        if not 0 < rectified_horizontal_fov_degrees < horizontal_fov_degrees < 180:
            raise ValueError("Camera fields of view must satisfy 0 < rectified < fisheye < 180")

        self.width = width
        self.height = height
        self.center_x = (width - 1) / 2
        self.center_y = (height - 1) / 2
        fisheye_half_fov = math.radians(horizontal_fov_degrees / 2)
        rectified_half_fov = math.radians(rectified_horizontal_fov_degrees / 2)
        self.fisheye_focal = (width / 2) / fisheye_half_fov
        self.source_focal = (width / 2) / math.tan(fisheye_half_fov)
        self.rectified_focal = (width / 2) / math.tan(rectified_half_fov)
        self.source_fovy_degrees = math.degrees(
            2 * math.atan(height / (2 * self.source_focal))
        )

        columns, rows = np.meshgrid(
            np.arange(width, dtype=np.float32),
            np.arange(height, dtype=np.float32),
        )
        dx = columns - self.center_x
        dy = rows - self.center_y
        radius = np.hypot(dx, dy)
        theta = radius / self.fisheye_focal
        source_scale = np.zeros_like(radius)
        np.divide(
            self.source_focal * np.tan(theta),
            radius,
            out=source_scale,
            where=radius > 0,
        )
        source_scale[radius == 0] = self.source_focal / self.fisheye_focal
        self._fisheye_map_x = self.center_x + dx * source_scale
        self._fisheye_map_y = self.center_y + dy * source_scale
        invalid = theta >= math.pi / 2
        self._fisheye_map_x[invalid] = -1
        self._fisheye_map_y[invalid] = -1

        rectified_radius = np.hypot(dx, dy)
        rectified_theta = np.arctan(rectified_radius / self.rectified_focal)
        rectified_scale = np.zeros_like(rectified_radius)
        np.divide(
            self.fisheye_focal * rectified_theta,
            rectified_radius,
            out=rectified_scale,
            where=rectified_radius > 0,
        )
        rectified_scale[rectified_radius == 0] = (
            self.fisheye_focal / self.rectified_focal
        )
        self._rectify_map_x = self.center_x + dx * rectified_scale
        self._rectify_map_y = self.center_y + dy * rectified_scale

    def simulate_fisheye(self, pinhole_frame):
        return cv2.remap(
            pinhole_frame,
            self._fisheye_map_x,
            self._fisheye_map_y,
            cv2.INTER_LINEAR,
            borderMode=cv2.BORDER_CONSTANT,
            borderValue=(0, 0, 0),
        )

    def rectify(self, fisheye_frame):
        return cv2.remap(
            fisheye_frame,
            self._rectify_map_x,
            self._rectify_map_y,
            cv2.INTER_LINEAR,
            borderMode=cv2.BORDER_CONSTANT,
            borderValue=(0, 0, 0),
        )

    def source_pixel(self, rectified_x, rectified_y):
        scale = self.source_focal / self.rectified_focal
        source_x = self.center_x + (rectified_x - self.center_x) * scale
        source_y = self.center_y + (rectified_y - self.center_y) * scale
        return (
            int(np.clip(round(source_x), 0, self.width - 1)),
            int(np.clip(round(source_y), 0, self.height - 1)),
        )
