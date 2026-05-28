# Hybrid SF3D + TripoSR Usage

This repo now has a separate experimental entry point:

```powershell
python hybrid_run.py examples\tapel-barong1.png --backend both --output-dir output_hybrid
```

Outputs are written side by side:

```text
output_hybrid\0\triposr\mesh.obj
output_hybrid\0\sf3d\mesh.glb
```

## Backend Modes

```powershell
python hybrid_run.py examples\tapel-barong1.png --backend triposr
python hybrid_run.py examples\tapel-barong1.png --backend sf3d
python hybrid_run.py examples\tapel-barong1.png --backend both
```

- `triposr` uses this repo's existing TripoSR pipeline and exports OBJ with vertex colors.
- `sf3d` uses Stability AI's SF3D pipeline and exports textured UV-unwrapped GLB.
- `both` runs both pipelines on the same preprocessed input for comparison.

By default, TripoSR uses `stabilityai/TripoSR`. You can point to a local or custom
Hugging Face model with:

```powershell
python hybrid_run.py examples\tapel-barong1.png --backend triposr --triposr-model path_or_hf_repo_id
```

## SF3D Setup

SF3D is not a drop-in checkpoint for TripoSR. It uses a separate Python package and
model API. Install the official SF3D repo/package first, then authenticate with
Hugging Face because `stabilityai/stable-fast-3d` is gated.

Typical setup:

```powershell
git clone https://github.com/Stability-AI/stable-fast-3d ..\stable-fast-3d
pip install -r ..\stable-fast-3d\requirements.txt
huggingface-cli login
```

On Windows, install SF3D from inside its own folder so the local packages resolve
correctly. If `texture_baker` cannot see `torch` during build, install the local
packages without build isolation:

```powershell
cd C:\Users\msise\stable-fast-3d
pip install -r requirements.txt
pip install --no-build-isolation .\texture_baker
pip install --no-build-isolation .\uv_unwrapper
```

Then run:

```powershell
python hybrid_run.py examples\tapel-barong1.png --backend sf3d --sf3d-repo ..\stable-fast-3d
```

You can also set the path once for the current PowerShell session:

```powershell
$env:SF3D_REPO="..\stable-fast-3d"
python hybrid_run.py examples\tapel-barong1.png --backend sf3d
```

## Lower VRAM Settings

```powershell
python hybrid_run.py examples\tapel-barong1.png --backend both --mc-resolution 128 --chunk-size 4096 --texture-resolution 512
```

On Windows, SF3D's `texture_baker` may compile CPU-only unless you have the full
CUDA toolkit. The hybrid runner therefore defaults SF3D to CPU on Windows. You
can make that explicit:

```powershell
python hybrid_run.py examples\tapel-barong1.png --backend both --sf3d-repo ..\stable-fast-3d --sf3d-device cpu
```

## What This Hybrid Does

This is an inference-level hybrid runner. It does not merge the neural weights of
TripoSR and SF3D. A true learned hybrid would require architecture work and
training/fine-tuning, because SF3D has a different output stack for UVs, textures,
material parameters, and remeshing.
