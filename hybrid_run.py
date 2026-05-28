import argparse
import os
import sys
from contextlib import nullcontext
from typing import List

import numpy as np
import rembg
import torch
from PIL import Image

from tsr.system import TSR
from tsr.utils import remove_background as tsr_remove_background
from tsr.utils import resize_foreground as tsr_resize_foreground


def get_device(requested: str) -> str:
    if requested != "auto":
        return requested
    if torch.cuda.is_available():
        return "cuda:0"
    if hasattr(torch.backends, "mps") and torch.backends.mps.is_available():
        return "mps"
    return "cpu"


def preprocess_image(path: str, rembg_session, foreground_ratio: float) -> Image.Image:
    image = tsr_remove_background(Image.open(path).convert("RGBA"), rembg_session)
    image = tsr_resize_foreground(image, foreground_ratio)
    image_np = np.array(image).astype(np.float32) / 255.0
    image_np = image_np[:, :, :3] * image_np[:, :, 3:4] + (1 - image_np[:, :, 3:4]) * 0.5
    return Image.fromarray((image_np * 255.0).astype(np.uint8))


def preprocess_rgba(path: str, rembg_session, foreground_ratio: float) -> Image.Image:
    image = tsr_remove_background(Image.open(path).convert("RGBA"), rembg_session)
    return tsr_resize_foreground(image, foreground_ratio)


def run_triposr(args, image_paths: List[str], device: str, rembg_session) -> None:
    model = TSR.from_pretrained(
        args.triposr_model,
        config_name="config.yaml",
        weight_name="model.ckpt",
    )
    model.renderer.set_chunk_size(args.chunk_size)
    model.to(device)
    model.eval()

    for index, image_path in enumerate(image_paths):
        out_dir = os.path.join(args.output_dir, str(index), "triposr")
        os.makedirs(out_dir, exist_ok=True)

        image = preprocess_image(image_path, rembg_session, args.foreground_ratio)
        image.save(os.path.join(out_dir, "input.png"))

        with torch.inference_mode():
            scene_codes = model([image], device=device)
            mesh = model.extract_mesh(
                scene_codes,
                has_vertex_color=True,
                resolution=args.mc_resolution,
            )[0]

        mesh.export(os.path.join(out_dir, "mesh.obj"))


def run_sf3d(args, image_paths: List[str], device: str, rembg_session) -> None:
    sf3d_device = get_device(args.sf3d_device) if args.sf3d_device else device
    if sf3d_device.startswith("cuda") and not torch.cuda.is_available():
        sf3d_device = "cpu"

    if args.sf3d_repo:
        sys.path.insert(0, os.path.abspath(args.sf3d_repo))

    try:
        from sf3d.system import SF3D
    except ImportError as exc:
        if exc.name != "sf3d":
            raise
        raise RuntimeError(
            "SF3D is not installed. Clone/install Stability-AI/stable-fast-3d, "
            "pass its path with --sf3d-repo, "
            "accept the gated Hugging Face model terms, then run "
            "`huggingface-cli login` before using --backend sf3d or both."
        ) from exc

    model = SF3D.from_pretrained(
        args.sf3d_model,
        config_name="config.yaml",
        weight_name="model.safetensors",
    )
    model.to(sf3d_device)
    model.eval()

    for index, image_path in enumerate(image_paths):
        out_dir = os.path.join(args.output_dir, str(index), "sf3d")
        os.makedirs(out_dir, exist_ok=True)

        image = preprocess_rgba(image_path, rembg_session, args.foreground_ratio)
        image.save(os.path.join(out_dir, "input.png"))

        autocast = (
            torch.autocast(device_type="cuda", dtype=torch.bfloat16)
            if "cuda" in sf3d_device
            else nullcontext()
        )
        with torch.inference_mode(), autocast:
            mesh, _ = model.run_image(
                [image],
                bake_resolution=args.texture_resolution,
                remesh=args.remesh_option,
                vertex_count=args.target_vertex_count,
            )

        if isinstance(mesh, list):
            mesh = mesh[0]
        mesh.export(os.path.join(out_dir, "mesh.glb"), include_normals=True)


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Run TripoSR, SF3D, or both from the same input image set."
    )
    parser.add_argument("image", nargs="+", help="Input image path(s).")
    parser.add_argument(
        "--backend",
        choices=["triposr", "sf3d", "both"],
        default="both",
        help="Which reconstruction backend to run.",
    )
    parser.add_argument("--device", default="auto", help="auto, cuda:0, mps, or cpu.")
    parser.add_argument(
        "--sf3d-device",
        default="cpu" if os.name == "nt" else None,
        help="Device for SF3D. Defaults to cpu on Windows because texture_baker often builds CPU-only.",
    )
    parser.add_argument("--output-dir", default="output_hybrid")
    parser.add_argument("--foreground-ratio", type=float, default=0.85)
    parser.add_argument("--triposr-model", default="stabilityai/TripoSR")
    parser.add_argument("--sf3d-model", default="stabilityai/stable-fast-3d")
    parser.add_argument(
        "--sf3d-repo",
        default=os.environ.get("SF3D_REPO"),
        help="Path to a local Stability-AI/stable-fast-3d checkout.",
    )
    parser.add_argument("--chunk-size", type=int, default=8192)
    parser.add_argument("--mc-resolution", type=int, default=192)
    parser.add_argument("--texture-resolution", type=int, default=1024)
    parser.add_argument(
        "--remesh_option",
        choices=["none", "triangle", "quad"],
        default="none",
    )
    parser.add_argument("--target_vertex_count", type=int, default=-1)
    args = parser.parse_args()

    os.makedirs(args.output_dir, exist_ok=True)
    device = get_device(args.device)
    if device.startswith("cuda") and not torch.cuda.is_available():
        device = "cpu"

    rembg_session = rembg.new_session()

    if args.backend in ["triposr", "both"]:
        run_triposr(args, args.image, device, rembg_session)
    if args.backend in ["sf3d", "both"]:
        run_sf3d(args, args.image, device, rembg_session)


if __name__ == "__main__":
    main()
