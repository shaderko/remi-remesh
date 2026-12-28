"""Run with python test_remesh.py after installing the wheel."""
import sys
import unittest

import numpy as np

import remi_remesh as engine


def grid(n):
    x, y = np.meshgrid(np.linspace(-1, 1, n), np.linspace(-1, 1, n))
    v = np.stack((x, y, x * 0), axis=2).reshape(-1, 3)
    ids = np.arange(n*n).reshape(n, n)[:-1, :-1].ravel()
    f = (ids[:, None] + [0, 1, n+1, 0, n+1, n]).reshape(-1, 3)
    return v, f


def cube():
    v = np.array([[i & 1, (i >> 1) & 1, i >> 2] for i in range(8)], dtype=float)
    q = np.array([[0, 4, 6, 2], [1, 3, 7, 5], [0, 1, 5, 4],
                  [2, 6, 7, 3], [0, 2, 3, 1], [4, 5, 7, 6]])
    return v, q[:, [0, 1, 2, 0, 2, 3]].reshape(-1, 3)


class NativeTests(unittest.TestCase):
    def assert_closed(self, result):
        v, f = result["vertices"], result["triangles"]
        self.assertTrue(np.all(np.isfinite(v)))
        self.assertEqual(len(np.unique(f)), len(v))
        a, b, c = v[f].transpose(1, 0, 2)
        normals = np.cross(b-a, c-a)
        self.assertTrue((np.linalg.norm(normals, axis=1) > 0).all())
        self.assertGreater((a*normals).sum(), 0)
        edges = f[:, [0, 1, 1, 2, 2, 0]].reshape(-1, 2).astype(np.int64)
        ids = edges[:, 0]*len(v) + edges[:, 1]
        self.assertEqual(len(np.unique(ids)), len(ids))
        np.testing.assert_array_equal(np.sort(ids), np.sort(edges[:, 1]*len(v) + edges[:, 0]))

    def test_budget_and_density(self):
        v, f = grid(101)

        def right(p, **options):
            result = engine.simplify(p, f, target_vertices=1000, **options)
            self.assertTrue(result["reached"])
            self.assertEqual(len(result["vertices"]), 1000)
            return np.count_nonzero(result["vertices"][:, 0] > 0)

        self.assertTrue(400 < right(v) < 600)
        self.assertGreater(right(v, eye=(1, 0, .2), distance_power=1), 620)
        self.assertLess(right(v, eye=(-1, 0, .2), distance_power=1), 380)
        self.assertGreater(right(v, importance=np.where(v[:, 0] > 0, 40, 1)), 750)
        x, y = v[:, 0], v[:, 1]
        v[:, 2] = np.where(x > 0, .025*np.sin(27*x)*np.sin(25*y), 0)
        self.assertGreater(right(v), 750)

    def test_voxels_and_budget(self):
        v, f = cube()
        neutral = engine.remesh(v, f, voxel_size=.04)
        self.assert_closed(neutral)
        self.assert_closed(engine.remesh(v, f[:, ::-1], voxel_size=.04))
        expanded = engine.remesh(v, f, voxel_size=.04, offset=1)
        self.assert_closed(expanded)
        np.testing.assert_allclose(np.ptp(neutral["vertices"], axis=0), 1, atol=.003)
        np.testing.assert_allclose(np.ptp(expanded["vertices"], axis=0), 1.08, atol=.003)
        reduced = engine.simplify(**neutral, target_vertices=123)
        self.assert_closed(reduced)
        self.assertEqual(len(reduced["vertices"]), 123)
        repeat = engine.simplify(**neutral, target_vertices=123)
        for key in ("vertices", "triangles"):
            np.testing.assert_array_equal(reduced[key], repeat[key])

    def test_open_sheet(self):
        v, f = grid(32)
        self.assert_closed(engine.remesh(v, f, voxel_size=.08, offset=1))
        with self.assertRaises(ValueError):
            engine.remesh(v, f, voxel_size=.08)

    def test_zero_length_edge(self):
        v, f = cube()
        v[0] = v[1]
        result = engine.simplify(v, f, target_vertices=7)
        self.assert_closed(result)
        self.assertEqual(len(result["vertices"]), 7)

    def test_uv_seam(self):
        v, f = grid(51)
        uv = v[f, :2].copy()
        uv[uv[:, :, 0].mean(axis=1) > 0, :, 0] += 3
        r = engine.simplify(v, f, target_vertices=500, uv=uv)
        self.assertTrue(r["reached"])
        mapped = uv.reshape(-1, 2)[r["source_corners"]]
        self.assertLess(np.ptp(mapped[:, :, 0], axis=1).max(), 1.01)
        a, b, c = mapped.transpose(1, 0, 2)
        self.assertTrue(((b[:, 0]-a[:, 0])*(c[:, 1]-a[:, 1]) >
                         (b[:, 1]-a[:, 1])*(c[:, 0]-a[:, 0])).all())

    def test_lods_share_input_indices_and_protect_secondary_uv(self):
        v, f = grid(33)
        uv = np.stack([v[f, :2], v[f, :2]]).astype('f')
        uv[1, :, :, 0] *= -2
        uv[1, uv[0, :, :, 0].mean(axis=1) > 0, :, 0] += 3
        targets = [1024, 512, 256]
        levels = engine.lods(v, f, targets=targets, uv=uv)
        self.assertEqual(len(levels), len(targets))
        protected = np.flatnonzero((np.abs(v[:, :2]) == 1).any(axis=1) | (v[:, 0] == 0))
        for target, result in zip(targets, levels):
            fresh = engine.simplify(v, f, target_triangles=target, uv=uv, lock_boundaries=True)
            for key in ("vertices", "triangles", "source_vertices", "source_triangles", "source_corners"):
                np.testing.assert_array_equal(result[key], fresh[key])
            self.assertTrue(np.isin(protected, result["source_vertices"]).all())
            src = result["source_corners"]
            np.testing.assert_array_equal(f.ravel()[src], result["source_vertices"][result["triangles"]])
            for layer in uv:
                points = layer.reshape(-1, 2)[src]
                a, b, c = points.transpose(1, 0, 2)
                signed = (b[:, 0]-a[:, 0])*(c[:, 1]-a[:, 1])-(b[:, 1]-a[:, 1])*(c[:, 0]-a[:, 0])
                self.assertTrue((signed > 0).all() or (signed < 0).all())
        for invalid in [[], [10, 20], [10, 0]]:
            with self.assertRaises(ValueError):
                engine.lods(v, f, targets=invalid)

    def test_unreachable_and_invalid(self):
        v, f = cube()
        locked = engine.simplify(v, f, target_vertices=4, locked=np.ones(8))
        self.assertFalse(locked["reached"])
        self.assertEqual(len(locked["vertices"]), 8)
        tetra = engine.simplify(v, f, target_vertices=3)
        self.assertFalse(tetra["reached"])
        self.assert_closed(tetra)
        for options in ({}, {"target_vertices": 2}, {"target_vertices": 7, "target_triangles": 7},
                        {"target_vertices": 7, "importance": np.zeros(8)},
                        {"target_vertices": 7, "uv": np.empty((1, 3, 2))}):
            with self.assertRaises(ValueError):
                engine.simplify(v, f, **options)
        with self.assertRaises(ValueError):
            engine.simplify(v, f-1, target_vertices=4)
        with self.assertRaises(ValueError):
            engine.remesh(v, f, voxel_size=.0001)
        v[0, 0] = np.nan
        with self.assertRaises(ValueError):
            engine.remesh(v, f, voxel_size=.1)


if __name__ == "__main__":
    tests = unittest.main(argv=[sys.argv[0]], exit=False)
    if not tests.result.wasSuccessful():
        raise AssertionError("Native geometry regression failed")
