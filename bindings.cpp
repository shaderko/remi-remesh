#include "remesh.h"
#include <cstring>
#include <pybind11/numpy.h>
#include <pybind11/stl.h>

namespace py = pybind11;
using namespace remi;
namespace {
template <class T> using Array = py::array_t<T, py::array::c_style | py::array::forcecast>;

Mesh input(Array<double> positions, py::array triangles) {
    if (positions.ndim() != 2 || positions.shape(1) != 3 || triangles.ndim() != 2 ||
        triangles.shape(1) != 3 || (triangles.dtype().kind() != 'i' && triangles.dtype().kind() != 'u'))
        throw std::invalid_argument("Expected positions (N,3) and integer triangles (M,3)");
    Array<int64_t> ids(triangles);
    Mesh mesh;
    mesh.vertices.resize(positions.shape(0));
    mesh.triangles.resize(ids.shape(0));
    static_assert(sizeof(Point) == 3 * sizeof(double));
    if (positions.size())
        std::memcpy(mesh.vertices.data(), positions.data(), positions.nbytes());
    for (py::ssize_t i = 0; i < ids.size(); ++i) {
        auto id = ids.data()[i];
        if (id < 0 || id >= positions.shape(0))
            throw std::invalid_argument("Invalid triangle index");
        mesh.triangles[i / 3][i % 3] = Index(id);
    }
    return mesh;
}
template <class T> std::vector<T> attribute(py::object data, size_t n) {
    if (data.is_none())
        return {};
    Array<T> a(data);
    if (a.ndim() != 1 || size_t(a.size()) != n)
        throw std::invalid_argument("Expected one value per input vertex");
    return {a.data(), a.data() + n};
}
template <class T> py::array_t<Index> indices(const std::vector<T> &data) {
    py::array_t<Index> a(data.size() * sizeof(T) / sizeof(Index));
    if (!data.empty())
        std::memcpy(a.mutable_data(), data.data(), a.nbytes());
    return a;
}
py::dict output(const Mesh &mesh) {
    py::array_t<double> v({py::ssize_t(mesh.vertices.size()), py::ssize_t(3)});
    std::memcpy(v.mutable_data(), mesh.vertices.data(), v.nbytes());
    py::dict result;
    result["vertices"] = v;
    result["triangles"] = indices(mesh.triangles).reshape({-1, 3});
    return result;
}
Reduction reduction(const Mesh &mesh, double detail, std::array<double, 3> eye, double distance_power,
                    py::object importance, py::object locked, py::object uv, bool lock_boundaries) {
    Reduction settings;
    settings.detail = detail;
    settings.eye = {eye[0], eye[1], eye[2]};
    settings.distance_power = distance_power;
    settings.importance = attribute<float>(importance, mesh.vertices.size());
    settings.locked = attribute<uint8_t>(locked, mesh.vertices.size());
    settings.lock_boundaries = lock_boundaries;
    if (!uv.is_none()) {
        Array<float> a(uv);
        const int base = a.ndim() == 4 ? 1 : 0;
        if (a.ndim() != base + 3 || a.shape(0) == 0 || size_t(a.shape(base)) != mesh.triangles.size() ||
            a.shape(base + 1) != 3 || a.shape(base + 2) != 2)
            throw std::invalid_argument("Expected UVs (M,3,2) or (L,M,3,2)");
        size_t count = mesh.triangles.size() * 3;
        settings.uv_layers.resize(base ? a.shape(0) : 1);
        for (size_t i = 0; i < settings.uv_layers.size(); ++i) {
            auto &layer = settings.uv_layers[i];
            layer.resize(count);
            if (count)
                std::memcpy(layer.data(), a.data() + i * count * 2, count * 2 * sizeof(float));
        }
    }
    return settings;
}
py::dict output(const Result &r) {
    auto result = output(r.mesh);
    result["reached"] = r.reached;
    result["source_vertices"] = indices(r.source_vertices);
    result["source_triangles"] = indices(r.source_triangles);
    if (!r.source_corners.empty())
        result["source_corners"] = indices(r.source_corners).reshape({-1, 3});
    return result;
}
} // namespace
PYBIND11_MODULE(remi_remesh, m) {
    m.def(
        "simplify",
        [](Array<double> v, py::array f, Index target_vertices, Index target_triangles, double detail,
           std::array<double, 3> eye, double distance_power, py::object importance, py::object locked,
           py::object uv, bool lock_boundaries) {
            auto mesh = input(v, f);
            auto settings =
                reduction(mesh, detail, eye, distance_power, importance, locked, uv, lock_boundaries);
            settings.vertices = target_vertices;
            settings.triangles = target_triangles;
            Result r;
            {
                py::gil_scoped_release release;
                r = simplify(mesh, settings);
            }
            return output(r);
        },
        py::arg("vertices"), py::arg("triangles"), py::kw_only(), py::arg("target_vertices") = 0,
        py::arg("target_triangles") = 0, py::arg("detail") = 1., py::arg("eye") = std::array<double, 3>{},
        py::arg("distance_power") = 0., py::arg("importance") = py::none(), py::arg("locked") = py::none(),
        py::arg("uv") = py::none(), py::arg("lock_boundaries") = false);
    m.def(
        "lods",
        [](Array<double> v, py::array f, const std::vector<Index> &targets, double detail,
           std::array<double, 3> eye, double distance_power, py::object importance, py::object locked,
           py::object uv, bool lock_boundaries) {
            auto mesh = input(v, f);
            auto settings =
                reduction(mesh, detail, eye, distance_power, importance, locked, uv, lock_boundaries);
            std::vector<Result> results;
            {
                py::gil_scoped_release release;
                results = lods(mesh, targets, settings);
            }
            py::list levels;
            for (auto &r : results) {
                levels.append(output(r));
                r = Result{};
            }
            return levels;
        },
        py::arg("vertices"), py::arg("triangles"), py::kw_only(), py::arg("targets"), py::arg("detail") = 1.,
        py::arg("eye") = std::array<double, 3>{}, py::arg("distance_power") = 0.,
        py::arg("importance") = py::none(), py::arg("locked") = py::none(), py::arg("uv") = py::none(),
        py::arg("lock_boundaries") = true);
    m.def(
        "remesh",
        [](Array<double> v, py::array f, double size, double offset) {
            auto mesh = input(v, f);
            Mesh result;
            {
                py::gil_scoped_release release;
                result = remesh(mesh, size, offset);
            }
            return output(result);
        },
        py::arg("vertices"), py::arg("triangles"), py::kw_only(), py::arg("voxel_size"),
        py::arg("offset") = 0.);
}
