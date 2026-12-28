# remi-remesh

Portable C++17 voxel remeshing and adaptive triangle reduction. The core and
OBJ command use the standard library. The optional Python module uses NumPy.
Neither path loads Blender or MeshLab.

## Run without Blender

From this directory, build the executable and static library.

```sh
cmake -S . -B build -DCMAKE_BUILD_TYPE=Release
cmake --build build --config Release --parallel
cmake --install build --prefix local --config Release
local/bin/remi-remesh scan.obj reduced.obj --vertices 100000
local/bin/remi-remesh scan.obj rebuilt.obj --voxel 0.01 --offset 1 --vertices 100000
local/bin/remi-remesh scan.obj nearby.obj --vertices 100000 --eye 1 0 0.2 --detail 2
```

The command reads geometry from OBJ, fan-triangulates convex faces, and writes
triangles to a new OBJ. Triangulate concave polygons first. It drops materials,
normals and UVs. Use `--triangles N` for a triangle budget. Exit code 2 means the
output was saved but the constraints prevented the requested count. Exit code 1
indicates failure. The [C++ interface](remesh.h) accepts indexed arrays directly.

## Python

```sh
python -m pip install .
python test_remesh.py
python benchmark.py
```

```python
import numpy as np
import remi_remesh as engine

# xyz has shape (N, 3) and tri holds zero-based indices of shape (M, 3).
weights = np.where(xyz[:, 0] > 0, 4., 1.)
result = engine.simplify(xyz, tri, target_vertices=100_000, detail=1,
                         eye=(1., 0., 0.2), distance_power=1, importance=weights)
print(len(result["vertices"]), len(result["triangles"]), result["reached"])

# Alternatively, rebuild before reduction. Rebuilding changes connectivity.
surface = engine.remesh(xyz, tri, voxel_size=0.01, offset=0)
result = engine.simplify(**surface, target_vertices=100_000)

# Triangle budgets refer to the original mesh at each level.
levels = engine.lods(xyz, tri, targets=[200_000, 100_000, 50_000])
```

| Option | Effect |
|---|---|
| `target_vertices` | One budget for all connected parts. Each accepted collapse removes one referenced vertex. There is no upsampling. |
| `target_triangles` | Alternative budget. An interior collapse removes two faces, so the count can land one below the limit. |
| `detail` | Extra priority for local normal variation, from 0 to 10. The default is 1. Surface error still matters at zero. |
| `eye`, `distance_power` | Eye in mesh coordinates. Power 0 disables weighting. Power 1 weights by inverse squared distance, with a clamp near the eye. CLI `--eye` sets power 1 unless overridden. This does not test occlusion. |
| `importance` | Positive per-vertex multipliers. Larger values favor retaining detail. |
| `locked` | Boolean vector fixing selected vertices. |
| `lock_boundaries` | Fix open edges. Defaults to true for LODs and false for a standalone reduction. |
| `uv` | One map shaped (M, 3, 2) or multiple maps shaped (L, M, 3, 2). Pins split vertices, keeps positions at existing endpoints and rejects UV inversions. Reconstruct UVs with `uv.reshape(-1, 2)[result["source_corners"]]`. |

`lods` captures each requested level in one reduction. It reuses the same queue
and original error estimates. Every level references the original attributes.
For multiple UV maps use `uv.reshape(len(uv), -1, 2)[:, result["source_corners"]]`.
Seams and UV orientation checks apply to every layer.

The reducer accumulates area-weighted plane quadrics. It ranks candidate edges
in a shared queue with logarithmic error buckets. Local normal variation,
importance and distance enter the cost before any collapses. A small edge-length
penalty prevents arbitrary long collapses on flat patches. The solver checks
the vertex links, open boundaries, triangle orientation and local area before
committing a change. It does not check distant triangles for self-intersection.
Malformed or very high-valence neighborhoods can limit reduction.

The arrays `source_vertices` and `source_triangles` identify the surviving
indices. A vertex position can move during geometry-only simplification.
Unused vertices are discarded. Always check `reached` when the budget is strict.
Remi's Blender adapter rejects an over-budget result for an explicit vertex target.

## Voxel settings

Use direct simplification to retain small separate parts. To rebuild, pass
`voxel_size` in mesh units. The remesher evaluates distances near the triangles,
fills closed surfaces by oriented scanlines and triangulates shared cell
contours. It uses up to eight CPU workers. Use consistent winding. Open sheets
need a positive offset, usually 1 voxel. The Python and CLI default is 0.
The Blender preset keeps its existing 1-voxel expansion.

Fine gaps can close and small components can vanish. Unbalanced scanlines on
open or inconsistently wound inputs can leave cavities. The dense grid is
limited to 160 million samples and 8 million samples per XY slice. Finer grids
also generate more triangles and can take longer than the input-based timings.

## Measurements

Apple Silicon, macOS arm64, release build, CPython 3.13. Times are seconds.
The array API includes array conversion. File loading, disk checkpoints, UV
generation and baking are excluded. Native timings are medians of three runs.

| Input | Vertices | Direct to 100,000 | Voxel then 100,000 |
|---|---:|---:|---:|
| Wooden Glider | 1,024,728 | 2.11 | 0.98 |
| Leafwing | 1,057,376 | 2.24 | 0.81 |

Voxel runs used 512 cells along the longest extent and zero offset. They
produced fewer intermediate vertices and changed topology. Direct reduction
kept all 2 and 9 original components respectively. Both outputs were closed
and manifold. Timings vary with machine load and input connectivity.

At a matched **200,000 triangles**, the previous MeshLab filter ran in memory
with normal preservation, planar quadrics and successive halvings. Each
MeshLab time is one run. RMS measures distance from 200,000 area-weighted
source samples to the output in millionths of the source bounding-box diagonal.
Lower values mean less error. These two examples do not establish a general
quality advantage.

| Input | Remi seconds | MeshLab seconds | Remi RMS | MeshLab RMS |
|---|---:|---:|---:|---:|
| Wooden Glider | 1.94 | 15.30 | 11.784 | 14.035 |
| Leafwing | 2.46 | 16.71 | 22.462 | 22.745 |

Run `python benchmark.py model.obj` with PyMeshLab 2025.7.post1 installed to
repeat the comparison on any model. Without a file, the benchmark needs only
NumPy and remi-remesh. It makes a million-vertex grid with ripples on the
right half. Of 100,000 output vertices, 64,636 remained on that half with
view-independent reduction and 80,069 with the eye near the ripples.
