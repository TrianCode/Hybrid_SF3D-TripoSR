# Hybrid SF3D-TripoSR

Hybrid SF3D-TripoSR adalah aplikasi lokal untuk membuat model 3D dari satu gambar dengan dua backend:

- **TripoSR** untuk rekonstruksi mesh cepat dari image input.
- **Stable Fast 3D (SF3D)** untuk output GLB bertekstur/UV.
- **Hybrid** sebagai mode default Gradio, menjalankan TripoSR dan SF3D pada input yang sama.

> Catatan: hybrid di repo ini adalah hybrid pada level inference/pipeline. Model neural TripoSR dan SF3D tidak digabung atau dilatih ulang menjadi satu checkpoint.

## Fitur

- Gradio UI lokal di `http://127.0.0.1:7860`
- Backend selector: `Hybrid`, `TripoSR`, atau `SF3D`
- Background removal dengan `rembg`
- Export OBJ dan GLB ke folder `outputs/`
- Reference model opsional untuk metrik evaluasi asli
- No-reference estimated metrics untuk F1, UHD, TMD, CD, dan IoU
- Kontrol kualitas model, resolusi marching cubes, texture quality, dan smoothing

## Setup

Gunakan Python 3.8+; environment proyek ini sudah biasa dijalankan dengan Python 3.11.

```powershell
python -m venv .venv
.\.venv\Scripts\activate
pip install --upgrade setuptools
pip install -r requirements.txt
```

Jika memakai GPU, pastikan versi CUDA lokal cocok dengan build PyTorch yang terpasang.

## Setup SF3D

SF3D memakai repo/package terpisah. Clone repo resmi SF3D di sebelah folder proyek ini:

```powershell
git clone https://github.com/Stability-AI/stable-fast-3d ..\stable-fast-3d
cd ..\stable-fast-3d
pip install -r requirements.txt
```

Model `stabilityai/stable-fast-3d` dapat memerlukan akses Hugging Face:

```powershell
huggingface-cli login
```

Di Windows, jika package lokal SF3D bermasalah saat build, install tanpa build isolation:

```powershell
pip install --no-build-isolation .\texture_baker
pip install --no-build-isolation .\uv_unwrapper
```

Path SF3D default di aplikasi adalah:

```text
..\stable-fast-3d
```

Jika repo SF3D ada di lokasi lain, jalankan Gradio dengan:

```powershell
.\.venv\Scripts\python.exe gradio_app.py --sf3d-repo "D:\path\to\stable-fast-3d"
```

## Menjalankan Gradio

```powershell
.\.venv\Scripts\python.exe gradio_app.py --port 7860
```

Buka:

```text
http://127.0.0.1:7860
```

Untuk akses dari device lain di jaringan lokal:

```powershell
.\.venv\Scripts\python.exe gradio_app.py --listen --port 7860
```

## Mode Backend

### Hybrid

Mode default di UI.

- Menjalankan TripoSR untuk output OBJ.
- Menjalankan SF3D untuk output GLB.
- Cocok untuk membandingkan hasil cepat TripoSR dan hasil textured SF3D.

### TripoSR

- Menghasilkan OBJ dan GLB dari pipeline TripoSR.
- Lebih ringan dan cepat.

### SF3D

- Menghasilkan GLB dari Stable Fast 3D.
- Di Windows, aplikasi default memakai SF3D di CPU untuk menghindari masalah build CUDA pada texture baker.

## Output

File hasil generate disimpan ke:

```text
outputs/
```

Contoh nama output:

```text
outputs/model_YYYYMMDD_HHMMSS.obj
outputs/model_YYYYMMDD_HHMMSS.glb
outputs/sf3d_YYYYMMDD_HHMMSS.glb
```

## Metrik Evaluasi

UI menampilkan:

- **F1 Score**: semakin tinggi semakin baik.
- **Uniform Hausdorff Distance (UHD)**: semakin kecil semakin baik.
- **Tangent-Space Mean Distance (TMD)**: semakin kecil semakin baik.
- **Chamfer Distance (CD)**: semakin kecil semakin baik.
- **IoU Score**: semakin tinggi semakin baik.

### Dengan Reference Model

Jika upload reference model, metrik dihitung sebagai metrik perbandingan rekonstruksi:

- Mesh prediksi dan reference dinormalisasi ke pusat/skala yang sama.
- F1, UHD, CD memakai nearest-neighbor point sampling.
- TMD memakai nearest point dari distance matrix lalu displacement diproyeksikan ke tangent plane.
- IoU memakai voxel overlap setelah normalisasi.

Ini mode yang paling benar untuk evaluasi akademik/kuantitatif.

### Tanpa Reference Model

Jika tidak ada reference model, UI tetap mengisi semua metrik sebagai **Estimated** no-reference metrics.

Estimasi ini berbasis kualitas mesh, antara lain:

- jumlah vertices/faces
- watertight
- manifold/winding consistency
- regularity
- area uniformity
- proporsi bounding box
- volume relatif mesh

Nilai estimasi dibuat agar mudah dibaca di UI:

```text
Estimated F1 / IoU: lebih tinggi lebih baik
Estimated UHD / TMD / CD: lebih kecil lebih baik
```

Estimasi no-reference berguna untuk feedback cepat, tetapi bukan pengganti metrik ground-truth. Untuk evaluasi yang benar-benar akurat, gunakan reference model.

## CLI Hybrid Runner

Selain Gradio, repo ini juga punya runner CLI:

```powershell
.\.venv\Scripts\python.exe hybrid_run.py examples\tapel-barong1.png --backend both --output-dir output_hybrid
```

Mode backend:

```powershell
.\.venv\Scripts\python.exe hybrid_run.py examples\tapel-barong1.png --backend triposr
.\.venv\Scripts\python.exe hybrid_run.py examples\tapel-barong1.png --backend sf3d
.\.venv\Scripts\python.exe hybrid_run.py examples\tapel-barong1.png --backend both
```

Output CLI:

```text
output_hybrid\0\triposr\mesh.obj
output_hybrid\0\sf3d\mesh.glb
```

## Troubleshooting

### Gradio lama masih memakai kode lama

Restart proses Python yang menjalankan Gradio, lalu jalankan ulang:

```powershell
.\.venv\Scripts\python.exe gradio_app.py --port 7860
```

### SF3D tidak ditemukan

Pastikan repo SF3D ada di `..\stable-fast-3d`, atau jalankan dengan:

```powershell
.\.venv\Scripts\python.exe gradio_app.py --sf3d-repo "D:\path\to\stable-fast-3d"
```

### CUDA / torchmcubes error

Pastikan CUDA lokal cocok dengan versi CUDA PyTorch. Jika `torchmcubes` tidak punya CUDA support:

```powershell
pip uninstall torchmcubes
pip install git+https://github.com/tatsy/torchmcubes.git
```

### Out of memory

Coba:

- turunkan `Resolusi Marching Cubes`
- pilih kualitas `Konsep`
- turunkan texture quality
- gunakan backend TripoSR saja

## Referensi

- TripoSR: https://huggingface.co/stabilityai/TripoSR
- TripoSR paper: https://arxiv.org/abs/2403.02151
- Stable Fast 3D: https://github.com/Stability-AI/stable-fast-3d

## Citation

```BibTeX
@article{TripoSR2024,
  title={TripoSR: Fast 3D Object Reconstruction from a Single Image},
  author={Tochilkin, Dmitry and Pankratz, David and Liu, Zexiang and Huang, Zixuan and and Letts, Adam and Li, Yangguang and Liang, Ding and Laforte, Christian and Jampani, Varun and Cao, Yan-Pei},
  journal={arXiv preprint arXiv:2403.02151},
  year={2024}
}
```
