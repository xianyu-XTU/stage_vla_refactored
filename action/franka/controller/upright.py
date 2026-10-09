import torch


def object_upright_axis_angle_xyzw(
    quaternion,
    local_up_axis="z",
    max_angle_rad=0.02,
):
    """Return bounded world roll/pitch corrections for an object-local up axis."""

    quaternion = torch.as_tensor(quaternion, dtype=torch.float32)
    if quaternion.ndim != 2 or quaternion.shape[1] != 4:
        raise ValueError("Object quaternion must have shape [batch_size, 4]")
    if local_up_axis not in {"y", "-y", "z"}:
        raise ValueError("Local up axis must be 'y', '-y', or 'z'")
    if not 0.0 < float(max_angle_rad) <= float(torch.pi / 2.0):
        raise ValueError("Maximum leveling angle must lie in (0, pi/2]")

    quaternion = quaternion / quaternion.norm(
        dim=-1,
        keepdim=True,
    ).clamp_min(1.0e-9)
    x, y, z, w = quaternion.unbind(dim=-1)

    if local_up_axis in {"y", "-y"}:
        up_x = 2.0 * (x * y - w * z)
        up_y = 1.0 - 2.0 * (x.square() + z.square())
        up_z = 2.0 * (y * z + w * x)
    else:
        up_x = 2.0 * (x * z + w * y)
        up_y = 2.0 * (y * z - w * x)
        up_z = 1.0 - 2.0 * (x.square() + y.square())

    if local_up_axis == "-y":
        up_x, up_y, up_z = -up_x, -up_y, -up_z

    horizontal = torch.stack((up_x, up_y), dim=-1)
    horizontal_norm = horizontal.norm(dim=-1)
    tilt = torch.atan2(horizontal_norm, up_z).clamp(
        max=float(max_angle_rad)
    )
    correction_axis = torch.stack((up_y, -up_x), dim=-1)
    correction_axis /= horizontal_norm.clamp_min(1.0e-9).unsqueeze(-1)
    return correction_axis * tilt.unsqueeze(-1)
