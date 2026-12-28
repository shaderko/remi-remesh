#pragma once
#include <array>
#include <cstdint>
#include <vector>

namespace remi {
using Index = uint32_t;
using Triangle = std::array<Index, 3>;
struct Point {
    double x, y, z;
};
struct Mesh {
    std::vector<Point> vertices;
    std::vector<Triangle> triangles;
};

struct Reduction {
    // Exactly one limit. If topology prevents it, return the safest attainable mesh.
    Index vertices = 0, triangles = 0;
    double detail = 1;
    Point eye{};
    double distance_power = 0;
    std::vector<float> importance; // Optional positive multiplier per vertex.
    std::vector<uint8_t> locked;   // Optional fixed vertices.
    bool lock_boundaries = false;
    using UVLayer = std::vector<std::array<float, 2>>;
    std::vector<UVLayer> uv_layers; // Per-layer UV pairs in triangle corner order.
};

struct Result {
    Mesh mesh;
    std::vector<Index> source_vertices, source_triangles, source_corners;
    bool reached = false;
};

Mesh remesh(const Mesh &mesh, double voxel_size, double offset = 0);
Result simplify(const Mesh &mesh, const Reduction &options);
// Non-increasing triangle targets. Each level maps directly back to the input.
std::vector<Result> lods(const Mesh &mesh, const std::vector<Index> &targets, const Reduction &options = {});
} // namespace remi
