"""Read URDF poses in metres and radians. Convert rotation matrices at the USD boundary."""

import numpy as np
from scipy.spatial.transform import Rotation


def urdf_origin(element):
    origin = element.find("origin")
    pose = np.eye(4)
    if origin is not None:
        pose[:3, 3] = np.fromstring(origin.get("xyz", "0 0 0"), sep=" ")
        pose[:3, :3] = Rotation.from_euler(
            "xyz", np.fromstring(origin.get("rpy", "0 0 0"), sep=" ")
        ).as_matrix()
    return pose


def usd_quat(matrix):
    from pxr import Gf

    return Gf.Quatf(*Rotation.from_matrix(matrix).as_quat(scalar_first=True).tolist())
