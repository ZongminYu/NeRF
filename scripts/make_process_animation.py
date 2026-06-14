from __future__ import annotations

import argparse
import math
import sys
from pathlib import Path

import imageio.v2 as imageio
import numpy as np
from PIL import Image, ImageDraw, ImageOps

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT / "src"))

from course_nerf.visualization import save_video  # noqa: E402


CANVAS_SIZE = (1600, 896)
BACKGROUND = (245, 247, 250)
TEXT = (22, 28, 36)
SUBTEXT = (90, 97, 110)
ACCENT = (46, 111, 255)
ACCENT_2 = (255, 170, 0)
ACCENT_3 = (220, 20, 60)
CARD = (255, 255, 255)
BORDER = (220, 226, 235)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Create a continuous NeRF process animation.")
    parser.add_argument("--frames-dir", required=True)
    parser.add_argument("--trajectory-file", required=False)
    parser.add_argument("--render-summary", default="outputs\\smoke_report\\figures\\render_summary.png")
    parser.add_argument("--orbit-gif", default="outputs\\smoke_report\\orbit.gif")
    parser.add_argument("--output-dir", default="outputs\\process_animation")
    parser.add_argument("--fps", type=int, default=12)
    return parser.parse_args()


def load_positions(path: Path) -> np.ndarray:
    values = np.loadtxt(path, comments="#")
    return values[:, 1:4]


def fit_image(image: Image.Image, size: tuple[int, int]) -> Image.Image:
    return ImageOps.fit(image.convert("RGB"), size, method=Image.Resampling.LANCZOS)


def draw_card(draw: ImageDraw.ImageDraw, box: tuple[int, int, int, int], title: str) -> None:
    draw.rounded_rectangle(box, radius=18, fill=CARD, outline=BORDER, width=2)
    draw.text((box[0] + 18, box[1] + 12), title, fill=TEXT)


def alpha(value: float) -> int:
    return int(max(0.0, min(1.0, value)) * 255)


def normalize_positions(positions: np.ndarray, width: int, height: int) -> np.ndarray:
    x = positions[:, 0]
    z = positions[:, 2]
    x = (x - x.min()) / max(x.max() - x.min(), 1e-6)
    z = (z - z.min()) / max(z.max() - z.min(), 1e-6)
    px = 26 + x * (width - 52)
    py = height - (26 + z * (height - 52))
    return np.stack([px, py], axis=-1)


def make_panorama_strip(images: list[Image.Image], size: tuple[int, int]) -> Image.Image:
    segment_width = max(1, size[0] // len(images))
    strip = Image.new("RGB", size, color=(250, 250, 250))
    for index, image in enumerate(images):
        crop_width = max(20, image.width // 5)
        left = max(0, image.width // 2 - crop_width // 2)
        crop = image.crop((left, 0, left + crop_width, image.height))
        resized = fit_image(crop, (segment_width, size[1]))
        strip.paste(resized, (index * segment_width, 0))
    return strip


def load_orbit_frames(path: Path, limit: int = 24) -> list[Image.Image]:
    if not path.exists():
        return []
    frames = [Image.fromarray(frame[..., :3]) for frame in imageio.mimread(path)]
    return frames[:limit]


def make_canvas(title: str, subtitle: str, progress_text: str) -> tuple[Image.Image, ImageDraw.ImageDraw]:
    canvas = Image.new("RGB", CANVAS_SIZE, color=BACKGROUND)
    draw = ImageDraw.Draw(canvas)
    draw.text((36, 18), title, fill=TEXT)
    draw.text((36, 50), subtitle, fill=SUBTEXT)
    draw.rounded_rectangle((1320, 18, 1560, 62), radius=14, fill=(232, 238, 255))
    draw.text((1340, 31), progress_text, fill=ACCENT)
    return canvas, draw


def phase_input_observations(images: list[Image.Image], fps: int) -> list[np.ndarray]:
    frames: list[np.ndarray] = []
    duration = fps * 2
    panel_box = (36, 96, 1564, 860)

    cols = 4
    thumb_w = 340
    thumb_h = 190
    x_offsets = [70, 430, 790, 1150]
    y_offsets = [140, 390]

    for step in range(duration):
        progress = (step + 1) / duration
        canvas, draw = make_canvas(
            "NeRF Process Animation",
            "Step 1: input several monocular observations of the same indoor scene.",
            "Phase 1 / 5",
        )
        draw_card(draw, panel_box, "Input observations")

        visible = min(len(images), max(1, int(progress * len(images) + 0.2)))
        for index, image in enumerate(images[:visible]):
            row, col = divmod(index, cols)
            x = x_offsets[col]
            y = y_offsets[row]
            thumb = fit_image(image, (thumb_w, thumb_h))
            canvas.paste(thumb, (x, y))
            draw.rounded_rectangle((x - 4, y - 4, x + thumb_w + 4, y + thumb_h + 4), radius=10, outline=ACCENT, width=2)
            draw.text((x, y + thumb_h + 12), f"Frame {index + 1}", fill=SUBTEXT)

        draw.text((60, 780), "These frames are the multi-view evidence NeRF will fit.", fill=TEXT)
        frames.append(np.asarray(canvas).astype(np.float32) / 255.0)
    return frames


def phase_camera_and_rays(images: list[Image.Image], positions_2d: np.ndarray, fps: int) -> list[np.ndarray]:
    frames: list[np.ndarray] = []
    duration = fps * 3
    left_box = (36, 96, 760, 860)
    right_box = (800, 96, 1564, 860)
    scene_center = np.array([430, 470], dtype=np.float32)

    for step in range(duration):
        progress = (step + 1) / duration
        canvas, draw = make_canvas(
            "NeRF Process Animation",
            "Step 2: camera poses locate each frame, then rays leave the camera center through pixels.",
            "Phase 2 / 5",
        )
        draw_card(draw, left_box, "Current view")
        draw_card(draw, right_box, "Trajectory and ray casting")

        active_index = min(len(images) - 1, int(progress * len(images)))
        current = fit_image(images[active_index], (660, 420))
        canvas.paste(current, (72, 170))
        draw.text((72, 610), f"Active observation: frame {active_index + 1}", fill=TEXT)
        draw.ellipse((382, 606, 398, 622), fill=ACCENT_3)
        draw.text((412, 605), "Camera center on the image plane", fill=SUBTEXT)

        # trajectory
        offset_x, offset_y = 830, 140
        traj_w, traj_h = 680, 300
        draw.rounded_rectangle((offset_x, offset_y, offset_x + traj_w, offset_y + traj_h), radius=12, outline=BORDER, width=2)
        draw.text((offset_x + 18, offset_y + 14), "Top-view camera trajectory", fill=TEXT)
        if len(positions_2d) > 1:
            scaled = positions_2d.copy()
            scaled[:, 0] += offset_x
            scaled[:, 1] += offset_y + 40
            visible_pts = max(2, int(progress * len(scaled)))
            draw.line([tuple(point) for point in scaled[:visible_pts]], fill=ACCENT, width=4)
            for idx, point in enumerate(scaled[:visible_pts]):
                color = ACCENT_3 if idx == visible_pts - 1 else (102, 153, 255)
                radius = 7 if idx == visible_pts - 1 else 4
                draw.ellipse((point[0] - radius, point[1] - radius, point[0] + radius, point[1] + radius), fill=color)
            draw.text((offset_x + 18, offset_y + traj_h - 28), "Red point = current camera pose", fill=SUBTEXT)
            camera_origin = scaled[visible_pts - 1]
        else:
            camera_origin = np.array([offset_x + 40, offset_y + traj_h // 2], dtype=np.float32)

        # scene + rays
        scene_box = (830, 480, 1510, 820)
        draw.rounded_rectangle(scene_box, radius=12, outline=BORDER, width=2)
        draw.text((848, 494), "Rays in the scene", fill=TEXT)
        draw.ellipse((scene_center[0] - 90, scene_center[1] - 70, scene_center[0] + 90, scene_center[1] + 70), fill=(226, 236, 255), outline=(160, 190, 255), width=3)
        draw.text((scene_center[0] - 65, scene_center[1] - 10), "Scene volume", fill=TEXT)

        if len(positions_2d) > 1:
            source = np.array([1020 + (camera_origin[0] - offset_x) * 0.7, 770 - (camera_origin[1] - offset_y) * 0.35], dtype=np.float32)
        else:
            source = np.array([930, 760], dtype=np.float32)
        draw.ellipse((source[0] - 9, source[1] - 9, source[0] + 9, source[1] + 9), fill=ACCENT_3)
        draw.text((source[0] + 16, source[1] - 12), "Current camera", fill=ACCENT_3)

        targets = [
            scene_center + np.array([-70, -30]),
            scene_center + np.array([10, 0]),
            scene_center + np.array([75, 45]),
        ]
        ray_progress = min(1.0, progress * 1.3)
        for index, target in enumerate(targets):
            intermediate = source + ray_progress * (target - source)
            draw.line([tuple(source), tuple(intermediate)], fill=ACCENT, width=4)
            if ray_progress > 0.95:
                for ratio in np.linspace(0.18, 0.88, 6):
                    sample = source + ratio * (target - source)
                    draw.ellipse((sample[0] - 4, sample[1] - 4, sample[0] + 4, sample[1] + 4), fill=ACCENT_2)
                draw.ellipse((target[0] - 7, target[1] - 7, target[0] + 7, target[1] + 7), outline=(255, 215, 0), width=3)
                draw.text((target[0] + 10, target[1] - 10), f"hit {index + 1}", fill=(170, 120, 0))
        draw.text((850, 788), "Rays originate from the camera center and pass through pixels into 3D space.", fill=SUBTEXT)
        frames.append(np.asarray(canvas).astype(np.float32) / 255.0)
    return frames


def phase_field_construction(images: list[Image.Image], fps: int) -> list[np.ndarray]:
    frames: list[np.ndarray] = []
    duration = fps * 3
    left_box = (36, 96, 760, 860)
    right_box = (800, 96, 1564, 860)

    camera_positions = np.array([[140, 710], [170, 250], [640, 470]], dtype=np.float32)
    scene_point = np.array([430, 470], dtype=np.float32)
    grid_x, grid_y = np.meshgrid(np.linspace(900, 1500, 20), np.linspace(190, 760, 16))
    grid_points = np.stack([grid_x, grid_y], axis=-1).reshape(-1, 2)
    strengths = np.exp(-(((grid_points[:, 0] - 1170) / 180) ** 2 + ((grid_points[:, 1] - 470) / 160) ** 2))

    for step in range(duration):
        progress = (step + 1) / duration
        canvas, draw = make_canvas(
            "NeRF Process Animation",
            "Step 3: all sampled rays supervise one shared MLP, which becomes a continuous 3D feature / radiance field.",
            "Phase 3 / 5",
        )
        draw_card(draw, left_box, "From multiple views to one shared field")
        draw_card(draw, right_box, "Implicit 3D field F(x, d)")

        for index, image in enumerate(images[:3]):
            size = (180, 110)
            pos = [(70, 180), (70, 350), (70, 520)][index]
            thumb = fit_image(image, size)
            canvas.paste(thumb, pos)
            draw.text((pos[0], pos[1] + 122), f"View {index + 1}", fill=SUBTEXT)

        for cam_idx, camera in enumerate(camera_positions):
            draw.ellipse((camera[0] - 9, camera[1] - 9, camera[0] + 9, camera[1] + 9), fill=ACCENT_3)
            draw.text((camera[0] + 14, camera[1] - 12), f"C{cam_idx + 1}", fill=ACCENT_3)
            target = scene_point + np.array([(-1) ** cam_idx * 10, (cam_idx - 1) * 18], dtype=np.float32)
            visible_length = min(1.0, progress * 1.2)
            endpoint = camera + visible_length * (target - camera)
            draw.line([tuple(camera), tuple(endpoint)], fill=ACCENT, width=4)
            if visible_length > 0.85:
                for ratio in np.linspace(0.2, 0.85, 5):
                    sample = camera + ratio * (target - camera)
                    draw.ellipse((sample[0] - 4, sample[1] - 4, sample[0] + 4, sample[1] + 4), fill=ACCENT_2)

        draw.ellipse((scene_point[0] - 95, scene_point[1] - 70, scene_point[0] + 95, scene_point[1] + 70), outline=(170, 190, 220), width=3)
        draw.text((330, 375), "shared scene space", fill=TEXT)
        draw.rounded_rectangle((250, 720, 610, 800), radius=16, fill=(237, 243, 255), outline=(184, 202, 255), width=2)
        draw.text((282, 742), "Positional encoding + shared MLP", fill=ACCENT)
        draw.text((250, 815), "All rays update the same network, so one continuous field is learned.", fill=SUBTEXT)

        visible_points = max(10, int(progress * len(grid_points)))
        for idx, point in enumerate(grid_points[:visible_points]):
            strength = strengths[idx]
            color = (
                int(255 * min(1.0, 0.85 + 0.15 * strength)),
                int(160 * (1 - strength) + 40 * strength),
                int(120 * (1 - strength) + 255 * strength),
            )
            radius = 3 + int(4 * strength)
            draw.ellipse((point[0] - radius, point[1] - radius, point[0] + radius, point[1] + radius), fill=color)

        draw.rounded_rectangle((930, 720, 1470, 800), radius=16, fill=(250, 243, 234), outline=(255, 216, 176), width=2)
        draw.text((950, 740), "At convergence: any 3D point x can be queried", fill=(150, 90, 0))
        draw.text((950, 770), "MLP(x, d) -> feature, sigma, rgb", fill=(150, 90, 0))
        frames.append(np.asarray(canvas).astype(np.float32) / 255.0)
    return frames


def phase_rendering_and_panorama(images: list[Image.Image], panorama_strip: Image.Image, orbit_frames: list[Image.Image], render_summary: Image.Image | None, fps: int) -> list[np.ndarray]:
    frames: list[np.ndarray] = []
    duration = fps * 3
    left_box = (36, 96, 760, 860)
    right_box = (800, 96, 1564, 860)
    panorama_target = fit_image(panorama_strip, (680, 210))

    for step in range(duration):
        progress = (step + 1) / duration
        canvas, draw = make_canvas(
            "NeRF Process Animation",
            "Step 4: query new camera rays, volume-render colors along each ray, then sweep them into a wide-view output.",
            "Phase 4 / 5",
        )
        draw_card(draw, left_box, "Querying the learned field")
        draw_card(draw, right_box, "Rendered output")

        query_panel = (70, 160, 720, 780)
        draw.rounded_rectangle(query_panel, radius=14, outline=BORDER, width=2)
        draw.text((88, 175), "Novel camera emits new rays", fill=TEXT)
        camera = np.array([150, 700], dtype=np.float32)
        field_center = np.array([450, 470], dtype=np.float32)
        draw.ellipse((camera[0] - 10, camera[1] - 10, camera[0] + 10, camera[1] + 10), fill=ACCENT_3)
        draw.ellipse((field_center[0] - 95, field_center[1] - 75, field_center[0] + 95, field_center[1] + 75), fill=(229, 238, 255), outline=(180, 198, 255), width=3)
        draw.text((390, 465), "learned 3D field", fill=TEXT)
        for angle in [-0.35, -0.1, 0.15, 0.4]:
            direction = np.array([math.cos(angle), math.sin(angle)], dtype=np.float32)
            target = camera + np.array([420 * direction[0], -260 + 340 * direction[1]])
            endpoint = camera + progress * (target - camera)
            draw.line([tuple(camera), tuple(endpoint)], fill=ACCENT, width=4)
            if progress > 0.55:
                for ratio in np.linspace(0.2, 0.9, 6):
                    sample = camera + ratio * (target - camera)
                    draw.ellipse((sample[0] - 3, sample[1] - 3, sample[0] + 3, sample[1] + 3), fill=ACCENT_2)
        draw.rounded_rectangle((90, 780, 700, 830), radius=12, fill=(236, 245, 255), outline=(190, 210, 255), width=2)
        draw.text((112, 795), "For each ray: sample -> MLP -> alpha compositing -> pixel color", fill=ACCENT)

        if orbit_frames:
            orbit_frame = fit_image(orbit_frames[int(progress * (len(orbit_frames) - 1))], (320, 220))
            canvas.paste(orbit_frame, (840, 160))
            draw.text((840, 392), "Novel-view render sweep", fill=SUBTEXT)
        elif render_summary is not None:
            canvas.paste(fit_image(render_summary, (320, 220)), (840, 160))
            draw.text((840, 392), "Rendered RGB / depth / opacity", fill=SUBTEXT)

        draw.text((840, 450), "Panorama-style wide view generated from a moving virtual camera", fill=TEXT)
        reveal_width = max(1, int(progress * panorama_target.width))
        panorama_crop = panorama_target.crop((0, 0, reveal_width, panorama_target.height))
        panorama_canvas = Image.new("RGB", panorama_target.size, color=(250, 250, 250))
        panorama_canvas.paste(panorama_crop, (0, 0))
        canvas.paste(panorama_canvas, (840, 500))
        draw.rounded_rectangle((838, 498, 1522, 714), radius=12, outline=BORDER, width=2)
        draw.text((840, 730), "This panel shows the final wide-view / panorama-like presentation output.", fill=SUBTEXT)
        frames.append(np.asarray(canvas).astype(np.float32) / 255.0)
    return frames


def phase_summary(images: list[Image.Image], fps: int) -> list[np.ndarray]:
    frames: list[np.ndarray] = []
    duration = fps * 2
    for _ in range(duration):
        canvas, draw = make_canvas(
            "NeRF Process Animation",
            "Complete pipeline: observations -> poses -> rays -> 3D field -> rendering -> wide-view output.",
            "Phase 5 / 5",
        )
        draw_card(draw, (36, 96, 1564, 860), "Final takeaway")
        summary = [
            "1. Input several monocular frames of the same indoor scene.",
            "2. Use camera poses to place each frame in space.",
            "3. Rays leave camera centers and sample many 3D points.",
            "4. All samples update one shared MLP, forming a continuous 3D feature / radiance field.",
            "5. Query new rays from novel cameras and volume-render them into wide-view results.",
        ]
        y = 170
        for line in summary:
            draw.text((88, y), line, fill=TEXT)
            y += 68

        x = 900
        for index, image in enumerate(images[:3]):
            thumb = fit_image(image, (180, 120))
            canvas.paste(thumb, (x + index * 200, 240))
        draw.text((920, 390), "Input observations", fill=SUBTEXT)

        draw.rounded_rectangle((860, 470, 1500, 720), radius=18, fill=(233, 240, 255), outline=(180, 200, 255), width=3)
        draw.text((920, 540), "Shared implicit field F(x, d)", fill=ACCENT)
        draw.text((920, 585), "stores geometry + appearance continuously", fill=ACCENT)
        draw.text((920, 630), "and can be queried from unseen viewpoints", fill=ACCENT)
        frames.append(np.asarray(canvas).astype(np.float32) / 255.0)
    return frames


def main() -> None:
    args = parse_args()
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    frame_paths = sorted(Path(args.frames_dir).glob("*.png"))[:8]
    if len(frame_paths) < 2:
        raise FileNotFoundError(f"Need at least two extracted frames in {args.frames_dir}")
    images = [Image.open(path).convert("RGB") for path in frame_paths]

    if args.trajectory_file and Path(args.trajectory_file).exists():
        positions = load_positions(Path(args.trajectory_file))
        sample_ids = np.linspace(0, len(positions) - 1, len(images)).astype(int)
        positions_2d = normalize_positions(positions[sample_ids], 680, 260)
    else:
        positions_2d = np.array([[50, 240], [200, 120], [390, 200], [590, 80], [640, 180]])

    panorama_strip = make_panorama_strip(images, (680, 210))
    orbit_frames = load_orbit_frames(Path(args.orbit_gif))
    render_summary = Image.open(args.render_summary).convert("RGB") if Path(args.render_summary).exists() else None

    frames: list[np.ndarray] = []
    frames.extend(phase_input_observations(images, args.fps))
    frames.extend(phase_camera_and_rays(images, positions_2d, args.fps))
    frames.extend(phase_field_construction(images, args.fps))
    frames.extend(phase_rendering_and_panorama(images, panorama_strip, orbit_frames, render_summary, args.fps))
    frames.extend(phase_summary(images, args.fps))

    save_video(frames, output_dir / "nerf_process_animation.mp4", fps=args.fps)
    save_video(frames, output_dir / "nerf_process_animation.gif", fps=args.fps)


if __name__ == "__main__":
    main()
