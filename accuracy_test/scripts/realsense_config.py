import json, yaml
import pyrealsense2 as rs
ctx = rs.context()
dev = ctx.query_devices()[0]
serial = dev.get_info(rs.camera_info.serial_number)
pipeline = rs.pipeline()
cfg = rs.config()
cfg.enable_device(serial)
cfg.enable_stream(rs.stream.color, 640, 480, rs.format.bgr8, 30)
cfg.enable_stream(rs.stream.depth, 640, 480, rs.format.z16, 30)
profile = pipeline.start(cfg)
color_intr = profile.get_stream(rs.stream.color).as_video_stream_profile().get_intrinsics()
depth_intr = profile.get_stream(rs.stream.depth).as_video_stream_profile().get_intrinsics()
depth_scale = profile.get_device().first_depth_sensor().get_depth_scale()
pipeline.stop()
intr = {
    "camera_model": "pinhole",
    "fx": color_intr.fx,
    "fy": color_intr.fy,
    "cx": color_intr.ppx,
    "cy": color_intr.ppy,
    "width": color_intr.width,
    "height": color_intr.height,
    "distortion_model": color_intr.model.name,
    "distortion_coeffs": list(color_intr.coeffs),
    "depth_scale": depth_scale,
    "frame_id": "d455_color_optical_frame",
}
print(yaml.safe_dump(intr, allow_unicode=True))