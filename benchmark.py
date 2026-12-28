"""Time the array API. With OBJ paths, also measure MeshLab on identical triangles."""
import argparse
from pathlib import Path
import time

import numpy as np

import remi_remesh as engine


def timed(fn, runs):
    seconds = []
    for _ in range(runs):
        t = time.perf_counter()
        result = fn()
        seconds.append(time.perf_counter() - t)
    return result, round(float(np.median(seconds)), 4)


def synthetic(args):
    from test_remesh import grid
    v, f = grid(1000)
    x, y = v[:, 0], v[:, 1]
    v[:, 2] = np.where(x > 0, .025*np.sin(27*x)*np.sin(25*y), 0)
    for power in (0, 1):
        result, seconds = timed(lambda: engine.simplify(
            v, f, target_vertices=args.vertices, eye=(1, 0, .2), distance_power=power), args.runs)
        assert result["reached"]
        p = result["vertices"]
        print("grid", len(v), "->", len(p), "seconds", seconds, "camera power", power,
              "vertices on detailed half", int(np.count_nonzero(p[:, 0] > 0)), flush=True)


def compare(path, args):
    import pymeshlab as ml
    source = ml.MeshSet()
    source.load_new_mesh(str(path))
    v = source.current_mesh().vertex_matrix().astype(np.float32)
    f = source.current_mesh().face_matrix().astype(np.int32)
    del source
    print(path, len(v), "vertices", len(f), "triangles", flush=True)
    direct, seconds = timed(lambda: engine.simplify(v, f, target_vertices=args.vertices), args.runs)
    assert direct["reached"]
    print("direct", len(direct["vertices"]), "vertices", seconds, "seconds", flush=True)
    size = float(np.ptp(v, axis=0).max()) / args.resolution

    def rebuild():
        mesh = engine.remesh(v, f, voxel_size=size, offset=args.offset)
        return engine.simplify(**mesh, target_vertices=args.vertices)

    rebuilt, seconds = timed(rebuild, args.runs)
    print("voxel + reduce", len(rebuilt["vertices"]), "vertices", seconds, "seconds", flush=True)
    # Draw once, with probability proportional to original triangle area.
    rng = np.random.default_rng(42)
    scale = 1e6 / np.linalg.norm(np.ptp(v.astype(float), axis=0))
    a, b, c = (v.astype(float)*scale)[f].transpose(1, 0, 2)
    weights = np.linalg.norm(np.cross(b-a, c-a), axis=1)
    ids = rng.choice(len(f), size=200000, p=weights/weights.sum())
    points = np.einsum("ijk,ij->ik", v[f[ids]].astype(float)*scale, rng.dirichlet([1, 1, 1], size=len(ids)))
    del a, b, c

    def metrics(label, positions, triangles, seconds):
        s = ml.MeshSet()
        s.add_mesh(ml.Mesh(positions*scale, triangles.astype(np.int32)))
        topo = s.get_topological_measures()
        s.add_mesh(ml.Mesh(points))
        s.compute_scalar_by_distance_from_another_mesh_per_vertex(measuremesh=1, refmesh=0, signeddist=False)
        d = s.current_mesh().vertex_scalar_array()
        print(label, len(triangles), "triangles", round(seconds, 4), "seconds",
              "RMS / p95 (ppm)", round(float(np.sqrt(np.mean(d*d))), 3),
              round(float(np.percentile(d, 95)), 3),
              "components", topo["connected_components_number"], "boundary edges", topo["boundary_edges"],
              "manifold", topo["is_mesh_two_manifold"], flush=True)

    target = args.triangles
    result, seconds = timed(lambda: engine.simplify(v, f, target_triangles=target), args.runs)
    metrics("Remi", result["vertices"], result["triangles"], seconds)
    # Match the previous absolute-target filter sequence in memory. Exclude all
    # OBJ/PLY round trips, initial mesh construction, sampling and quality checks.
    s = ml.MeshSet()
    s.add_mesh(ml.Mesh(v.astype(float), f))
    t = time.perf_counter()
    while s.current_mesh().face_number() > target+1:
        count = s.current_mesh().face_number()
        s.meshing_decimation_quadric_edge_collapse(
            targetfacenum=max(count//2, target), preserveboundary=False, preservenormal=True,
            planarquadric=True, optimalplacement=True, autoclean=True)
        if s.current_mesh().face_number() >= count:
            break
    seconds = time.perf_counter()-t
    metrics("MeshLab", s.current_mesh().vertex_matrix(), s.current_mesh().face_matrix(), seconds)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("paths", type=Path, nargs="*")
    parser.add_argument("--vertices", type=int, default=100000)
    parser.add_argument("--triangles", type=int, default=200000)
    parser.add_argument("--resolution", type=int, default=512)
    parser.add_argument("--offset", type=float, default=0.)
    parser.add_argument("--runs", type=int, default=3, help="Native repetitions, reported as a median")
    args = parser.parse_args()
    if args.runs < 1:
        parser.error("--runs must be positive")
    if not args.paths:
        synthetic(args)
    for path in args.paths:
        compare(path, args)
