import torch


def oriented_grasp_target(
    object_position,
    object_quaternion_xyzw,
    object_height_m,
    height_ratio,
    local_up_axis,
):
    """Offset a center of mass along an object-local upright axis."""

    position = torch.as_tensor(object_position, dtype=torch.float32)
    quaternion = torch.as_tensor(
        object_quaternion_xyzw,
        dtype=position.dtype,
        device=position.device,
    )
    height = torch.as_tensor(
        object_height_m,
        dtype=position.dtype,
        device=position.device,
    ).reshape(-1)
    if position.ndim != 2 or position.shape[1] != 3:
        raise ValueError("Object position must have shape [batch_size, 3]")
    if quaternion.shape != (position.shape[0], 4):
        raise ValueError("Object quaternion must have shape [batch_size, 4]")
    if height.numel() == 1:
        height = height.expand(position.shape[0])
    if height.shape != (position.shape[0],):
        raise ValueError("Object height must be scalar or one value per object")
    if local_up_axis not in {"y", "-y", "z"}:
        raise ValueError("Local up axis must be 'y', '-y', or 'z'")
    if not 0.0 < float(height_ratio) < 1.0:
        raise ValueError("Grasp height ratio must lie in (0, 1)")

    quaternion = quaternion / quaternion.norm(
        dim=-1,
        keepdim=True,
    ).clamp_min(1.0e-9)
    axis = {
        "y": (0.0, 1.0, 0.0),
        "-y": (0.0, -1.0, 0.0),
        "z": (0.0, 0.0, 1.0),
    }[local_up_axis]
    local_axis = position.new_tensor(axis).expand_as(position)
    xyz = quaternion[:, :3]
    w = quaternion[:, 3:4]
    cross = torch.linalg.cross(xyz, local_axis, dim=-1)
    world_axis = local_axis + 2.0 * (
        w * cross + torch.linalg.cross(xyz, cross, dim=-1)
    )
    offset = (float(height_ratio) - 0.5) * height
    return position + world_axis * offset.unsqueeze(-1)
