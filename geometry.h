#pragma once
#include "remesh.h"
#include <algorithm>
#include <cmath>
#include <limits>
#include <stdexcept>

namespace remi {
constexpr Index none = std::numeric_limits<Index>::max();
inline Point operator+(Point a, Point b) {
    return {a.x + b.x, a.y + b.y, a.z + b.z};
}
inline Point operator-(Point a, Point b) {
    return {a.x - b.x, a.y - b.y, a.z - b.z};
}
inline Point operator*(Point a, double s) {
    return {a.x * s, a.y * s, a.z * s};
}
inline double dot(Point a, Point b) {
    return a.x * b.x + a.y * b.y + a.z * b.z;
}
inline double norm2(Point a) {
    return dot(a, a);
}
inline Point cross(Point a, Point b) {
    return {a.y * b.z - a.z * b.y, a.z * b.x - a.x * b.z, a.x * b.y - a.y * b.x};
}
inline bool finite(Point p) {
    return std::isfinite(p.x) && std::isfinite(p.y) && std::isfinite(p.z);
}
struct Bounds {
    Point lo, hi;
    double size;
};
inline Bounds validate(const Mesh &m) {
    if (m.vertices.empty() || m.triangles.empty() || m.vertices.size() >= none ||
        m.triangles.size() >= none / 3)
        throw std::invalid_argument("Expected a non-empty indexed triangle mesh within 32-bit limits");
    Point a = m.vertices[0], b = a;
    for (Point p : m.vertices) {
        if (!finite(p))
            throw std::invalid_argument("Non-finite vertex");
        a = {std::min(p.x, a.x), std::min(p.y, a.y), std::min(p.z, a.z)};
        b = {std::max(p.x, b.x), std::max(p.y, b.y), std::max(p.z, b.z)};
    }
    for (const auto &t : m.triangles)
        if (std::max({t[0], t[1], t[2]}) >= m.vertices.size())
            throw std::invalid_argument("Triangle index out of bounds");
    double size = std::sqrt(norm2(b - a));
    if (!(size > 0 && std::isfinite(size)))
        throw std::invalid_argument("Invalid mesh extent");
    return {a, b, size};
}
} // namespace remi
