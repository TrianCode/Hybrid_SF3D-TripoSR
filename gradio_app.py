import logging
import os
import sys
import tempfile
import time

import gradio as gr
import numpy as np
import rembg
import torch
import trimesh
from PIL import Image
from functools import partial
import plotly.graph_objects as go
import plotly.express as px
import json

from tsr.system import TSR
from tsr.utils import remove_background, resize_foreground, to_gradio_3d_orientation
from tsr.evaluation import calculate_metrics

import argparse


# Configure CUDA memory settings
if torch.cuda.is_available():
    device = "cuda:0"
    # Lower default chunk size to reduce memory usage
    default_chunk_size = 8192
else:
    device = "cpu"
    default_chunk_size = 8192

model = TSR.from_pretrained(
    "stabilityai/TripoSR",
    config_name="config.yaml",
    weight_name="model.ckpt",
)

# adjust the chunk size to balance between speed and memory usage
model.renderer.set_chunk_size(default_chunk_size)
model.to(device)

rembg_session = rembg.new_session()

sf3d_model = None
sf3d_repo_path = os.environ.get("SF3D_REPO", os.path.join("..", "stable-fast-3d"))
sf3d_device = "cpu" if os.name == "nt" else device

# Global storage for historical metrics to enable comparison
metrics_history = []

def is_finite_metric(value):
    try:
        return np.isfinite(float(value))
    except (TypeError, ValueError):
        return False

def metric_output_value(metrics, key, default=0.0):
    value = metrics.get(key, default)
    return float(value) if is_finite_metric(value) else None

def format_metric(metrics, key, label, unavailable_text=None):
    value = metrics.get(key)
    if is_finite_metric(value):
        return f"{label}: {float(value):.4f}\n"
    if unavailable_text is not None:
        return f"{label}: {unavailable_text}\n"
    return ""

def create_metrics_radar_chart(current_metrics):
    """Create a radar chart comparing the current metrics with historical averages"""
    # Define metrics to show (lower is better for UHD, TMD, CD; higher is better for IoU and F1)
    metrics_to_show = {
        'f1_score': {'display': 'F1', 'invert': False},
        'uniform_hausdorff_distance': {'display': 'UHD', 'invert': True},
        'tangent_space_mean_distance': {'display': 'TMD', 'invert': True},
        'chamfer_distance': {'display': 'CD', 'invert': True},
        'iou_score': {'display': 'IoU', 'invert': False}
    }
    
    available_metrics = {
        k: v for k, v in metrics_to_show.items()
        if k in current_metrics and is_finite_metric(current_metrics[k])
    }
    
    # If we have no available metrics or no historical metrics, return empty chart
    if not available_metrics or len(metrics_history) == 0:
        # Create an empty figure with a message if no history
        fig = go.Figure()
        fig.add_annotation(
            text="Generate more models to see comparison with historical average",
            xref="paper", yref="paper",
            x=0.5, y=0.5,
            showarrow=False
        )
        fig.update_layout(title="Metrics Comparison")
        return fig
    
    # Calculate average of historical metrics
    avg_metrics = {}
    for metric_name in available_metrics.keys():
        # Check if all historical metrics have this key
        valid_hist = [
            hist for hist in metrics_history
            if metric_name in hist and is_finite_metric(hist[metric_name])
        ]
        if valid_hist:
            avg_metrics[metric_name] = sum(float(hist[metric_name]) for hist in valid_hist) / len(valid_hist)
        else:
            # If no historical data has this metric, use current value
            avg_metrics[metric_name] = current_metrics[metric_name]
    
    # Create data for the radar chart
    categories = [available_metrics[m]['display'] for m in available_metrics.keys()]
    
    # Normalize values for better visualization (invert where necessary)
    current_values = []
    history_values = []
    
    for metric_name, config in available_metrics.items():
        # Get raw values
        current_val = float(current_metrics[metric_name])
        avg_val = float(avg_metrics[metric_name])
        
        # For metrics where lower is better, invert for visualization
        if config['invert']:
            # Use a simple inversion formula for normalized values
            # Map to 0-1 scale where 1 is better
            max_val = max(current_val, avg_val) * 1.2  # 20% buffer
            if max_val <= 0:
                current_values.append(1.0)
                history_values.append(1.0)
            else:
                current_values.append(1 - (current_val / max_val))
                history_values.append(1 - (avg_val / max_val))
        else:
            current_values.append(current_val)
            history_values.append(avg_val)
    
    # Create the radar chart
    fig = go.Figure()
    
    # Add current metrics
    fig.add_trace(go.Scatterpolar(
        r=current_values,
        theta=categories,
        fill='toself',
        name='Current Model'
    ))
    
    # Add historical average
    fig.add_trace(go.Scatterpolar(
        r=history_values,
        theta=categories,
        fill='toself',
        name='Historical Average'
    ))
    
    # Update layout
    fig.update_layout(
        polar=dict(
            radialaxis=dict(
                visible=True,
                range=[0, 1]
            )
        ),
        showlegend=True,
        title="Metrics Comparison (Higher is Better)"
    )
    
    return fig

def create_metrics_bar_chart(current_metrics):
    """Create a bar chart for current metrics"""
    metrics_to_show = {
        'f1_score': {'display': 'F1 Score (↑)', 'color': 'purple'},
        'uniform_hausdorff_distance': {'display': 'UHD (↓)', 'color': 'red'},
        'tangent_space_mean_distance': {'display': 'TMD (↓)', 'color': 'orange'},
        'chamfer_distance': {'display': 'CD (↓)', 'color': 'green'},
        'iou_score': {'display': 'IoU (↑)', 'color': 'blue'}
    }
    
    available_metrics = {
        k: v for k, v in metrics_to_show.items()
        if k in current_metrics and is_finite_metric(current_metrics[k])
    }
    
    if not available_metrics:
        # Create an empty figure with a message if no metrics available
        fig = go.Figure()
        fig.add_annotation(
            text="No metrics available",
            xref="paper", yref="paper",
            x=0.5, y=0.5,
            showarrow=False
        )
        fig.update_layout(title="Metrics")
        return fig
    
    # Create lists for the bar chart
    names = [available_metrics[m]['display'] for m in available_metrics.keys()]
    values = [current_metrics[m] for m in available_metrics.keys()]
    colors = [available_metrics[m]['color'] for m in available_metrics.keys()]
    
    # Create the bar chart
    fig = go.Figure(data=[
        go.Bar(
            x=names,
            y=values,
            marker_color=colors
        )
    ])
    
    # Update layout
    fig.update_layout(
        title="Current Metrics",
        xaxis_title="Metric",
        yaxis_title="Value",
        yaxis=dict(
            title=dict(text="Value", font=dict(size=16)),
            tickfont=dict(size=14),
        )
    )
    
    return fig

def check_input_image(input_image):
    if input_image is None:
        raise gr.Error("No image uploaded!")


def preprocess(input_image, do_remove_background, foreground_ratio):
    def fill_background(image):
        image = np.array(image).astype(np.float32) / 255.0
        image = image[:, :, :3] * image[:, :, 3:4] + (1 - image[:, :, 3:4]) * 0.5
        return Image.fromarray((image * 255.0).astype(np.uint8))

    if do_remove_background:
        image = input_image.convert("RGB")
        image = remove_background(image, rembg_session)
        image = resize_foreground(image, foreground_ratio)
        image = fill_background(image)
    else:
        image = input_image
        if image.mode == "RGBA":
            image = fill_background(image)
            
    # Ensure image size is reasonable
    max_size = 512
    if max(image.size) > max_size:
        ratio = max_size / max(image.size)
        new_size = tuple(int(dim * ratio) for dim in image.size)
        image = image.resize(new_size, Image.Resampling.LANCZOS)
        
    return image


def preprocess_rgba(input_image, do_remove_background, foreground_ratio):
    if do_remove_background:
        image = input_image.convert("RGB")
        image = remove_background(image, rembg_session)
        image = resize_foreground(image, foreground_ratio)
    else:
        image = input_image.convert("RGBA")

    max_size = 512
    if max(image.size) > max_size:
        ratio = max_size / max(image.size)
        new_size = tuple(int(dim * ratio) for dim in image.size)
        image = image.resize(new_size, Image.Resampling.LANCZOS)

    return image


def get_sf3d_model():
    global sf3d_model
    if sf3d_model is not None:
        return sf3d_model

    repo_abs = os.path.abspath(sf3d_repo_path)
    if repo_abs not in sys.path:
        sys.path.insert(0, repo_abs)

    from sf3d.system import SF3D

    sf3d_model = SF3D.from_pretrained(
        "stabilityai/stable-fast-3d",
        config_name="config.yaml",
        weight_name="model.safetensors",
    )
    sf3d_model.to(sf3d_device)
    sf3d_model.eval()
    return sf3d_model


def fix_model_orientation(mesh):
    """Fix the orientation of the model for proper display"""
    # Rotate 90 degrees around X axis to match standard orientation
    rotation_matrix = trimesh.transformations.rotation_matrix(
        angle=np.pi/2,
        direction=[1, 0, 0],
        point=[0, 0, 0]
    )
    mesh.apply_transform(rotation_matrix)
    
    # Center the mesh
    mesh.vertices -= mesh.vertices.mean(axis=0)
    
    # Scale to fit in a unit cube
    scale = 1.0 / max(mesh.vertices.max(axis=0) - mesh.vertices.min(axis=0))
    mesh.vertices *= scale
    
    # Fix normals to ensure proper rendering
    mesh.fix_normals()
    
    # Ensure material properties aren't too reflective
    if hasattr(mesh, 'visual') and hasattr(mesh.visual, 'material'):
        # Reduce specularity to minimize bright reflections
        if hasattr(mesh.visual.material, 'specular'):
            mesh.visual.material.specular = [0.1, 0.1, 0.1, 1.0]
        # Set ambient color to ensure better visibility
        if hasattr(mesh.visual.material, 'ambient'):
            mesh.visual.material.ambient = [0.6, 0.6, 0.6, 1.0]
        # Adjust shininess to reduce glossy appearance
        if hasattr(mesh.visual.material, 'shininess'):
            mesh.visual.material.shininess = 0.1

    return mesh


def generate(image, mc_resolution, reference_model=None, formats=["obj", "glb"], 
             model_quality="Standar", texture_quality=7, smoothing_factor=0.3):
    try:
        # Clear CUDA cache before starting
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
            
        # Create a permanent output directory
        output_dir = os.path.join(os.getcwd(), "outputs")
        os.makedirs(output_dir, exist_ok=True)
        
        timestamp = time.strftime("%Y%m%d_%H%M%S")
        
        # Fix: Changed quality settings keys to match the model_quality parameter default value
        quality_settings = {
            "Konsep": {"chunk_size": 32768, "detail_factor": 0.5},
            "Standar": {"chunk_size": 16384, "detail_factor": 0.7},  # Changed from "Standard" to "Standar"
            "Tinggi": {"chunk_size": 8192, "detail_factor": 1.0}
        }
        
        model.renderer.set_chunk_size(quality_settings[model_quality]["chunk_size"])
        
        with torch.inference_mode():
            scene_codes = model(image, device=device)
            mesh = model.extract_mesh(
                scene_codes, 
                True, 
                resolution=min(mc_resolution, 192)
            )[0]
        
        mesh = to_gradio_3d_orientation(mesh)
        mesh = fix_model_orientation(mesh)
        
        # Apply smoothing if requested - using the proper method
        if smoothing_factor > 0:
            # Using laplacian_smooth instead of smoothed with proper parameters
            # This is the correct way to apply smoothing in trimesh
            if hasattr(mesh, 'vertices') and len(mesh.vertices) > 0:
                from trimesh import smoothing
                # Apply laplacian smoothing with the specified factor as iterations
                iterations = max(1, int(smoothing_factor * 10))  # Convert factor to iterations (1-10)
                smoothing.filter_laplacian(mesh, iterations=iterations)
        
        # Improve texture appearance by normalizing colors
        if hasattr(mesh, 'visual') and hasattr(mesh.visual, 'vertex_colors'):
            # Get vertex colors
            colors = mesh.visual.vertex_colors
            
            # Normalize brightness to prevent extreme bright spots
            # Convert to HSV for better manipulation
            import colorsys
            normalized_colors = np.zeros_like(colors)
            
            for i in range(len(colors)):
                r, g, b = colors[i][0]/255.0, colors[i][1]/255.0, colors[i][2]/255.0
                h, s, v = colorsys.rgb_to_hsv(r, g, b)
                
                # Cap brightness (v) to prevent overly bright spots
                v = min(v, 0.95)
                
                # Increase saturation slightly for better visual appeal
                s = min(s * 1.1, 1.0)
                
                r, g, b = colorsys.hsv_to_rgb(h, s, v)
                normalized_colors[i][0] = int(r * 255)
                normalized_colors[i][1] = int(g * 255)
                normalized_colors[i][2] = int(b * 255)
                normalized_colors[i][3] = colors[i][3]  # Keep alpha channel
            
            mesh.visual.vertex_colors = normalized_colors
        
        # Load reference model if provided
        reference_mesh = None
        if reference_model is not None:
            reference_mesh = trimesh.load(reference_model.name)
        
        # Calculate actual metrics
        metrics = calculate_metrics(mesh, reference_mesh)
        
        # Add current metrics to history (limit to last 10)
        global metrics_history
        metrics_history.append(metrics)
        if len(metrics_history) > 10:
            metrics_history = metrics_history[-10:]
        
        # Create visualization figures
        radar_chart = create_metrics_radar_chart(metrics)
        bar_chart = create_metrics_bar_chart(metrics)
        
        # Format metrics text
        if reference_mesh is not None:
            metrics_text = f"Metrics (compared to reference model):\n"
            metrics_text += format_metric(metrics, "f1_score", "F1 Score")
            metrics_text += format_metric(metrics, "uniform_hausdorff_distance", "Uniform Hausdorff Distance")
            metrics_text += format_metric(metrics, "tangent_space_mean_distance", "Tangent-Space Mean Distance", "failed to calculate")
            metrics_text += format_metric(metrics, "chamfer_distance", "Chamfer Distance")
            metrics_text += format_metric(metrics, "iou_score", "IoU Score").rstrip()
        else:
            metrics_text = f"Self-evaluation metrics:\n"
            metrics_text += format_metric(metrics, "f1_score", "Estimated F1 Score")
            metrics_text += format_metric(metrics, "uniform_hausdorff_distance", "Estimated Uniform Hausdorff Distance")
            metrics_text += format_metric(metrics, "tangent_space_mean_distance", "Estimated Tangent-Space Mean Distance")
            metrics_text += format_metric(metrics, "chamfer_distance", "Estimated Chamfer Distance")
            metrics_text += format_metric(metrics, "iou_score", "Estimated IoU Score")
            metrics_text += f"Note: These are no-reference estimates based on mesh quality. Use a reference mesh for true reconstruction metrics."
        
        # Save files with permanent paths
        rv = []
        for format in formats:
            file_path = os.path.join(output_dir, f"model_{timestamp}.{format}")
            if format == "glb":
                mesh.export(file_path, file_type="glb")
            else:
                # For OBJ, use improved texture settings
                mesh.export(
                    file_path,
                    file_type="obj",
                    include_texture=True,
                    include_normals=True,  # Ensure normals are included for better rendering
                    resolver=None,
                    mtl_name=f"model_{timestamp}.mtl"
                )
            rv.append(file_path)
        
        # Add metrics to return values
        rv.extend([
            metric_output_value(metrics, "f1_score"),
            metric_output_value(metrics, "uniform_hausdorff_distance"),
            metric_output_value(metrics, "tangent_space_mean_distance"),
            metric_output_value(metrics, "chamfer_distance"),
            # Try iou_score first, then fall back to iou if needed
            metric_output_value(metrics, "iou_score", metric_output_value(metrics, "iou")),
            metrics_text,
            radar_chart,
            bar_chart
        ])
        
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
            
        return rv
    except RuntimeError as e:
        if "CUDA out of memory" in str(e):
            if torch.cuda.is_available():
                torch.cuda.empty_cache()
            raise gr.Error("GPU memory error. Try 'Konsep' quality or lower resolution.")
        else:
            raise gr.Error(f"Generation error: {str(e)}")
    except Exception as e:
        raise gr.Error(f"Error: {str(e)}")


def generate_from_ui(
    input_image,
    do_remove_background,
    foreground_ratio,
    backend,
    mc_resolution,
    reference_model=None,
    model_quality="Standar",
    texture_quality=7,
    smoothing_factor=0.3,
):
    processed = preprocess(input_image, do_remove_background, foreground_ratio)
    output_dir = os.path.join(os.getcwd(), "outputs")
    os.makedirs(output_dir, exist_ok=True)
    timestamp = time.strftime("%Y%m%d_%H%M%S")

    obj_path = None
    glb_path = None
    metrics_payload = None

    if backend in ["TripoSR", "Hybrid"]:
        formats = ["obj", "glb"] if backend == "TripoSR" else ["obj"]
        triposr_result = generate(
            processed,
            mc_resolution,
            reference_model,
            formats,
            model_quality,
            texture_quality,
            smoothing_factor,
        )
        obj_path = triposr_result[0]
        if backend == "TripoSR":
            glb_path = triposr_result[1]
            metrics_payload = triposr_result[2:]
        else:
            metrics_payload = triposr_result[1:]

    if backend in ["SF3D", "Hybrid"]:
        sf3d_input = preprocess_rgba(input_image, do_remove_background, foreground_ratio)
        sf3d = get_sf3d_model()
        bake_resolution = max(256, min(1024, int(texture_quality) * 128))

        try:
            with torch.inference_mode():
                sf3d_mesh, _ = sf3d.run_image(
                    sf3d_input,
                    bake_resolution=bake_resolution,
                    remesh="none",
                    vertex_count=-1,
                )
        except NotImplementedError as exc:
            if "texture_baker_cpp::rasterize" not in str(exc) or "CUDA" not in str(exc):
                raise

            global sf3d_device
            sf3d_device = "cpu"
            sf3d.to(sf3d_device)
            if torch.cuda.is_available():
                torch.cuda.empty_cache()

            with torch.inference_mode():
                sf3d_mesh, _ = sf3d.run_image(
                    sf3d_input,
                    bake_resolution=bake_resolution,
                    remesh="none",
                    vertex_count=-1,
                )

        glb_path = os.path.join(output_dir, f"sf3d_{timestamp}.glb")
        sf3d_mesh.export(glb_path, include_normals=True)

        if metrics_payload is None:
            reference_mesh = None
            if reference_model is not None:
                reference_mesh = trimesh.load(reference_model.name)
            metrics = calculate_metrics(sf3d_mesh, reference_mesh)
            radar_chart = create_metrics_radar_chart(metrics)
            bar_chart = create_metrics_bar_chart(metrics)
            metrics_text = "SF3D metrics:\n"
            if reference_mesh is None:
                metrics_text += format_metric(metrics, "f1_score", "Estimated F1 Score")
                metrics_text += format_metric(metrics, "uniform_hausdorff_distance", "Estimated Uniform Hausdorff Distance")
                metrics_text += format_metric(metrics, "tangent_space_mean_distance", "Estimated Tangent-Space Mean Distance")
                metrics_text += format_metric(metrics, "chamfer_distance", "Estimated Chamfer Distance")
                metrics_text += format_metric(metrics, "iou_score", "Estimated IoU Score").rstrip()
            else:
                metrics_text += format_metric(metrics, "f1_score", "F1 Score")
                metrics_text += format_metric(metrics, "uniform_hausdorff_distance", "Uniform Hausdorff Distance")
                metrics_text += format_metric(metrics, "tangent_space_mean_distance", "Tangent-Space Mean Distance", "failed to calculate")
                metrics_text += format_metric(metrics, "chamfer_distance", "Chamfer Distance")
                metrics_text += format_metric(metrics, "iou_score", "IoU Score").rstrip()
            metrics_payload = [
                metric_output_value(metrics, "f1_score"),
                metric_output_value(metrics, "uniform_hausdorff_distance"),
                metric_output_value(metrics, "tangent_space_mean_distance"),
                metric_output_value(metrics, "chamfer_distance"),
                metric_output_value(metrics, "iou_score", metric_output_value(metrics, "iou")),
                metrics_text,
                radar_chart,
                bar_chart,
            ]

    return [processed, obj_path, glb_path] + metrics_payload


def run_example(image_pil):
    preprocessed = preprocess(image_pil, False, 0.9)
    mesh_obj, mesh_glb, f1, uhd, tmd, cd, iou, metrics_text, radar_chart, bar_chart = generate(
        preprocessed, 128, None, ["obj", "glb"],
        "Standar", 7, 0.3
    )
    return preprocessed, mesh_obj, mesh_glb, f1, uhd, tmd, cd, iou, metrics_text, radar_chart, bar_chart


with gr.Blocks(title="3D Model Generation") as interface:
    gr.Markdown(
        """    
# Generasi Model 3D dari Gambar

Unggah gambar untuk menghasilkan model 3D dengan parameter yang dapat disesuaikan.

## Fine-Tuning Parameters

- **Foreground Ratio**: Mengontrol seberapa banyak gambar yang dianggap sebagai latar depan saat pemrosesan. Nilai lebih tinggi akan lebih fokus pada objek utama.
- **Marching Cubes Resolution**: Mengontrol tingkat detail mesh 3D. Nilai lebih tinggi menciptakan model lebih detail tetapi membutuhkan daya pemrosesan lebih besar.
- **Kualitas Model**: Mengatur tingkat kualitas keseluruhan, mempengaruhi waktu pemrosesan dan detail hasil:
  - Draft: Lebih cepat tapi kurang detail
  - Standar: Pilihan seimbang untuk kebanyakan kasus
  - Tinggi: Lebih detail tapi pemrosesan lebih lambat
- **Kualitas Tekstur**: Mengontrol detail tekstur yang diterapkan pada model. Nilai lebih tinggi menciptakan tekstur lebih detail.
- **Mesh Smoothing**: Menerapkan penghalusan pada model akhir. Nilai lebih tinggi menciptakan permukaan lebih halus tapi mungkin kehilangan detail halus.

## Tips:
1. Jika hasil tidak memuaskan, coba sesuaikan parameter Foreground Ratio dan Mesh Smoothing.
2. Untuk model lebih detail, tingkatkan Marching Cubes Resolution dan atur Kualitas Model ke "Tinggi".
3. Lebih baik nonaktifkan "Hapus Latar Belakang" untuk contoh yang disediakan (kecuali yang terakhir) karena sudah diproses sebelumnya.
4. Nonaktifkan opsi "Hapus Latar Belakang" hanya jika gambar input Anda adalah RGBA dengan latar belakang transparan, konten gambar terpusat dan menempati lebih dari 70% lebar atau tinggi gambar.
5. Untuk metrik evaluasi yang akurat, unggah model referensi dalam format OBJ, GLB atau STL.
6. Waktu pemrosesan meningkat dengan pengaturan resolusi dan kualitas yang lebih tinggi.
    """
    )
    with gr.Row(variant="panel"):
        with gr.Column():
            with gr.Row():
                input_image = gr.Image(
                    label="Gambar Input",
                    image_mode="RGBA",
                    sources="upload",
                    type="pil",
                    elem_id="content_image",
                )
                processed_image = gr.Image(label="Processed Image", interactive=False)
            with gr.Row():
                with gr.Group():
                    do_remove_background = gr.Checkbox(
                        label="Hapus Latar Belakang", value=True
                    )
                    foreground_ratio = gr.Slider(
                        minimum=0.5,
                        maximum=1.0,
                        value=0.9,
                        step=0.05,
                        label="Foreground Ratio",
                    )
                    backend_mode = gr.Dropdown(
                        ["Hybrid", "TripoSR", "SF3D"],
                        value="Hybrid",
                        label="Reconstruction Backend",
                    )
                    mc_resolution = gr.Slider(
                        minimum=64,
                        maximum=256,
                        value=128,
                        step=16,
                        label="Resolusi Marching Cubes",
                    )
                    model_quality = gr.Dropdown(
                        ["Konsep", "Standar", "Tinggi"],  # Changed from ["Draft", "Standard", "High"]
                        value="Standar",  # Changed from "Standard"
                        label="Model Quality",
                    )
                    texture_quality = gr.Slider(
                        minimum=1,
                        maximum=10,
                        value=7,
                        step=1,
                        label="Kualitas Tekstur",
                    )
                    smoothing_factor = gr.Slider(
                        minimum=0.0,
                        maximum=1.0,
                        value=0.3,
                        step=0.1,
                        label="Mesh Smoothing",
                    )
                    reference_model = gr.File(
                        label="Reference Model (OBJ/GLB/STL) [optional]", 
                        file_types=[".obj", ".glb", ".stl"]
                    )
                    submit = gr.Button("Generate 3D Model", variant="primary")
                    evaluation_info = gr.Button("ℹ️ Metric Information", size="sm")
        
        with gr.Column():
            with gr.Tabs():
                with gr.TabItem("3D Visualization"):
                    output_model_obj = gr.Model3D(
                        label="Model 3D (OBJ)",
                        interactive=False
                    )
                    output_model_glb = gr.Model3D(
                        label="Model 3D (GLB)",
                        interactive=False
                    )
                with gr.TabItem("Metrik Evaluasi"):
                    with gr.Row():
                        f1_metric = gr.Number(label="F1 Score", value=0.0, precision=4)
                        uhd_metric = gr.Number(label="Uniform Hausdorff Distance", value=0.0, precision=4)
                        tmd_metric = gr.Number(label="Tangent-Space Mean Distance", value=0.0, precision=4)
                        cd_metric = gr.Number(label="Chamfer Distance", value=0.0, precision=4)
                        iou_metric = gr.Number(label="IoU Score", value=0.0, precision=4)
                    
                    with gr.Row():
                        metrics_text = gr.Textbox(
                            label="Metrik Lengkap", 
                            value="Hasilkan model untuk melihat metrik evaluasi.\n\nUntuk perbandingan yang lebih akurat, unggah model referensi.",
                            lines=6
                        )
                
                with gr.TabItem("Visualisasi Metrik"):
                    gr.Markdown("""
                    ### Visualisasi Perbandingan Metrik
                    
                    Diagram di bawah menunjukkan perbandingan metrik model saat ini dengan rata-rata historis.
                    Semakin besar nilai pada diagram radar, semakin baik kualitas metrik tersebut.
                    """)
                    with gr.Row():
                        radar_plot = gr.Plot(label="Perbandingan dengan Riwayat", show_label=False)
                    
                    gr.Markdown("""
                    ### Nilai Metrik Saat Ini
                    
                    Diagram batang di bawah menunjukkan nilai absolut dari metrik saat ini.
                    UHD, TMD, CD: nilai lebih rendah lebih baik (↓)
                    IoU: nilai lebih tinggi lebih baik (↑)
                    """)
                    with gr.Row():
                        bar_plot = gr.Plot(label="Nilai Metrik Saat Ini", show_label=False)
                    
                    gr.Markdown("""
                    **Petunjuk Metrik:**
                    - **F1 Score**: Mengukur keseimbangan antara presisi dan recall. Nilai lebih tinggi (0-1) menunjukkan kecocokan permukaan yang lebih baik.
                    - **Uniform Hausdorff Distance (UHD)**: Mengukur jarak maksimum antara permukaan mesh. Nilai lebih rendah menunjukkan kesamaan bentuk yang lebih baik.
                    - **Tangent-Space Mean Distance (TMD)**: Mengukur jarak rata-rata pada ruang tangensial. Nilai lebih rendah menunjukkan kesamaan bentuk lokal yang lebih baik.
                    - **Chamfer Distance (CD)**: Mengukur jarak rata-rata antar titik. Nilai lebih rendah menunjukkan kecocokan bentuk yang lebih baik.
                    - **IoU Score**: Mengukur volume tumpang tindih. Nilai lebih tinggi (0-1) menunjukkan kesamaan volume yang lebih baik.
                    
                    Untuk metrik evaluasi yang akurat, unggah model referensi.
                    """)
    
    with gr.Row(variant="panel"):
        gr.Examples(
            examples=[
                "examples/garuda-wisnu-kencana.png",
                "examples/tapel-barong1.png",
                "examples/tapel-barong2.png",
                "examples/pintu-belok.png",
            ],
            inputs=[input_image],
            outputs=[processed_image, output_model_obj, output_model_glb, f1_metric, uhd_metric, tmd_metric, cd_metric, iou_metric, metrics_text, radar_plot, bar_plot],
            cache_examples=False,
            fn=partial(run_example),
            label="Contoh",
            examples_per_page=20,
        )
    
    # Create a popup for evaluation metrics info
    evaluation_info_md = gr.Markdown(visible=False)
    
    def show_evaluation_info():
        return evaluation_info_md.update(visible=True), evaluation_info.update(visible=False)
    
    evaluation_info.click(
        fn=show_evaluation_info,
        inputs=[],
        outputs=[evaluation_info_md],
    )
        
    submit.click(fn=check_input_image, inputs=[input_image]).success(
        fn=generate_from_ui,
        inputs=[
            input_image, 
            do_remove_background, 
            foreground_ratio,
            backend_mode,
            mc_resolution,
            reference_model,
            model_quality,
            texture_quality,
            smoothing_factor
        ],
        outputs=[
            processed_image,
            output_model_obj, 
            output_model_glb,
            f1_metric,
            uhd_metric,
            tmd_metric,
            cd_metric,
            iou_metric,
            metrics_text,
            radar_plot,
            bar_plot
        ]
    )



if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--username', type=str, default=None, help='Username for authentication')
    parser.add_argument('--password', type=str, default=None, help='Password for authentication')
    parser.add_argument('--port', type=int, default=7860, help='Port to run the server listener on')
    parser.add_argument("--listen", action='store_true', help="launch gradio with 0.0.0.0 as server name")
    parser.add_argument("--share", action='store_true', help="make the UI accessible through gradio.live")
    parser.add_argument("--queuesize", type=int, default=1, help="launch gradio queue max_size")
    parser.add_argument("--sf3d-repo", type=str, default=sf3d_repo_path, help="Path to local stable-fast-3d repo")
    parser.add_argument("--sf3d-device", type=str, default=sf3d_device, help="Device for SF3D, usually cpu on Windows")
    
    args = parser.parse_args()
    sf3d_repo_path = args.sf3d_repo
    sf3d_device = args.sf3d_device
    
    # Configure queue before launch
    interface.queue(max_size=args.queuesize)
    
    # Prepare auth tuple
    auth = None
    if args.username and args.password:
        auth = (args.username, args.password)
    
    # Launch with simplified parameters
    try:
        interface.launch(
            server_port=args.port,
            server_name="0.0.0.0" if args.listen else None,
            share=args.share,
            auth=auth,
            debug=True,  # Add debug mode to see more detailed errors
            show_api=False,
        )
    except Exception as e:
        print(f"Failed to launch interface: {str(e)}")
        # Fallback keeps the same important launch flags instead of dropping share/port.
        interface.launch(
            server_port=args.port,
            server_name="0.0.0.0" if args.listen else None,
            share=args.share,
            auth=auth,
            show_api=False,
        )
