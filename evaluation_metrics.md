# Evaluation Metrics

This project reports reconstruction metrics in two modes:

- **Reference mode**: a user uploads a reference mesh. Metrics are calculated by comparing the generated mesh to that reference.
- **No-reference mode**: no reference mesh is provided. The UI reports estimated metrics derived from mesh quality signals.

Reference mode is the correct mode for quantitative evaluation. No-reference mode is intended for quick feedback in the Gradio UI.

## Metrics Shown In The UI

### F1 Score

- Range: `0.0` to `1.0`
- Higher is better.
- With a reference mesh, this is computed from precision and recall over nearest-neighbor surface samples.
- Without a reference mesh, this is shown as **Estimated F1 Score** and is based on mesh quality.

### Uniform Hausdorff Distance (UHD)

- Range: `0.0` to infinity
- Lower is better.
- With a reference mesh, this is the maximum of the directed nearest-neighbor distances between sampled surfaces.
- Without a reference mesh, this is shown as **Estimated Uniform Hausdorff Distance**.

Reference formula:

```text
UHD(P, G) = max(
  max_p min_g ||p - g||,
  max_g min_p ||g - p||
)
```

### Tangent-Space Mean Distance (TMD)

- Range: `0.0` to infinity
- Lower is better.
- With a reference mesh, this measures nearest-neighbor displacement projected into the tangent plane.
- Without a reference mesh, this is shown as **Estimated Tangent-Space Mean Distance**.

The implementation first selects the nearest point using the Euclidean point distance matrix, then projects the displacement:

```text
d_tangent(p, q) = ||(I - n n^T)(q_nearest - p)||
```

The symmetric TMD is:

```text
TMD(P, G) = 0.5 * (mean_p d_tangent(p, G) + mean_g d_tangent(g, P))
```

This avoids the incorrect behavior where a far-away point could be selected only because its tangent-projected distance was small.

### Chamfer Distance (CD)

- Range: `0.0` to infinity
- Lower is better.
- With a reference mesh, this is the sum of mean directed nearest-neighbor surface distances.
- Without a reference mesh, this is shown as **Estimated Chamfer Distance**.

Reference formula:

```text
CD(P, G) = mean_p min_g ||p - g|| + mean_g min_p ||g - p||
```

### IoU Score

- Range: `0.0` to `1.0`
- Higher is better.
- With a reference mesh, this is voxel overlap after normalizing both meshes to the same center and scale.
- Without a reference mesh, this is shown as **Estimated IoU Score** and is based on mesh quality.

## Reference Mode Details

When a reference mesh is provided:

1. The predicted and reference meshes are converted from `Scene` to `Trimesh` when needed.
2. Both meshes are centered and scaled by their largest bounding-box extent.
3. Surface points are sampled from both meshes.
4. F1, UHD, and CD use nearest-neighbor search with `scipy.spatial.cKDTree`.
5. TMD samples face normals and uses Euclidean nearest-neighbor pairing before tangent projection.
6. IoU voxelizes both normalized meshes and computes overlap/union of occupied cells.

This normalization makes the metrics less sensitive to global translation or scale differences.

## No-Reference Estimated Metrics

When no reference mesh is provided, true reconstruction metrics cannot be computed. The app therefore reports estimated metrics using mesh-health signals:

- vertex and face count
- watertightness
- manifold/winding consistency
- face area uniformity
- vertex-neighborhood regularity
- bounding-box balance
- relative mesh volume

The estimated scores are mapped to UI-friendly ranges:

```text
Estimated F1 / IoU: higher is better
Estimated UHD / TMD / CD: lower is better
```

These estimates are useful for fast visual feedback and comparisons between generated outputs from the same workflow. They should not be used as academic ground-truth metrics.

## Mesh Quality Metrics

The app also reports intrinsic mesh properties:

- **Vertices**: number of mesh vertices.
- **Faces**: number of mesh faces.
- **Watertight**: whether the mesh forms a closed surface.
- **Manifold**: practical manifold/winding consistency indicator.
- **Regularity**: how close average vertex neighborhood size is to a regular mesh.
- **Area Uniformity**: how consistent face areas are across the mesh.

## Recommended Interpretation

- Use **reference mode** when you need real quantitative reconstruction scores.
- Use **estimated no-reference mode** when you only need quick feedback while generating models.
- Compare no-reference estimated values only within the same app/settings, not against external papers or datasets.
