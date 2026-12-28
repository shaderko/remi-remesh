#include "geometry.h"
#include <atomic>
#include <future>
#include <thread>

namespace remi {
namespace {
struct Grid {
    int nx, ny, nz;
    Point anchor;
    static constexpr Point pad{3.371, 3.519, 3.683};
    double step;
    std::vector<float> field;

    Grid(Bounds b, double size) : anchor(b.lo), step(size) {
        if (!(size > 0 && std::isfinite(16 * size)) || b.size / size > 8192)
            throw std::invalid_argument("Invalid or excessively fine voxel size");
        // Fractional padding avoids systematic ray hits at aligned source vertices.
        Point d = (b.hi - b.lo) * (1 / size);
        nx = int(d.x) + 9;
        ny = int(d.y) + 9;
        nz = int(d.z) + 9;
        if (uint64_t(nx) * ny * nz > 160000000 || nx * ny > 8000000)
            throw std::invalid_argument("Voxel grid exceeds memory limit. Increase voxel size");
        field.resize(size_t(nx) * ny * nz, 9.f);
    }
};

// Evaluate only a narrow band of actual triangle distances. Use the oriented
// intersections of each X scanline to fill solids, including overlapping shells.
struct Facet {
    Point a, b, c, ab, bc, ca, n, na, nb, nc;
    double iab, ibc, ica;
    static double inverse(double v) { return v > 0 ? 1 / v : 0; }
    Facet(Point x, Point y, Point z) : a(x), b(y), c(z), ab(b - a), bc(c - b), ca(a - c) {
        n = cross(ab, c - a);
        n = n * inverse(std::sqrt(norm2(n)));
        na = cross(n, ab);
        nb = cross(n, bc);
        nc = cross(n, ca);
        iab = inverse(norm2(ab));
        ibc = inverse(norm2(bc));
        ica = inverse(norm2(ca));
    }
    static double edge(Point d, Point e, double inv) {
        return norm2(d - e * std::clamp(dot(d, e) * inv, 0., 1.));
    }
    double distance2(Point p, double plane) const {
        Point x = p - a, y = p - b, z = p - c;
        double d = std::numeric_limits<double>::infinity();
        if (dot(x, na) < 0)
            d = edge(x, ab, iab);
        if (dot(y, nb) < 0)
            d = std::min(d, edge(y, bc, ibc));
        if (dot(z, nc) < 0)
            d = std::min(d, edge(z, ca, ica));
        return std::isinf(d) ? plane * plane : d;
    }
    // Top-left rule in the projected YZ plane counts shared edge hits once.
    static bool covers(Point u, Point v, int y, int z) {
        double dy = v.y - u.y, dz = v.z - u.z;
        double s = dy * (z - u.z) - dz * (y - u.y);
        return s > 0 || (s == 0 && (dy > 0 || (dy == 0 && dz < 0)));
    }
    void sample(Grid &g, int low, int high, double band, int *events) const {
        if (norm2(n) == 0)
            return;
        int xmin = int(std::ceil(std::min({a.x, b.x, c.x}) - band));
        int xmax = int(std::max({a.x, b.x, c.x}) + band);
        int ymin = int(std::ceil(std::min({a.y, b.y, c.y}) - band));
        int ymax = int(std::max({a.y, b.y, c.y}) + band);
        int zmin = std::max(low, int(std::ceil(std::min({a.z, b.z, c.z}) - band)));
        int zmax = std::min(high - 1, int(std::max({a.z, b.z, c.z}) + band));
        Point u = n.x > 0 ? b : c, v = n.x > 0 ? c : b;
        for (int z = zmin; z <= zmax; ++z)
            for (int y = ymin; y <= ymax; ++y) {
                double plane = n.y * (y - a.y) + n.z * (z - a.z);
                int row = (z * g.ny + y) * g.nx;
                if (n.x != 0 && covers(a, u, y, z) && covers(u, v, y, z) && covers(v, a, y, z)) {
                    double hit = std::clamp(a.x - plane / n.x, double(xmin), double(xmax));
                    events[row - low * g.nx * g.ny + int(std::ceil(hit))] += n.x > 0 ? 1 : -1;
                }
                int start = xmin, end = xmax;
                if (std::abs(n.x) > .001) {
                    double hit = a.x - plane / n.x, radius = band / std::abs(n.x);
                    start = std::max(start, int(std::ceil(hit - radius)));
                    end = std::min(end, int(std::floor(hit + radius)));
                }
                for (int x = start; x <= end; ++x) {
                    double h = plane + n.x * (x - a.x);
                    float &d = g.field[row + x];
                    if (h * h >= d)
                        continue;
                    d = std::min(d, float(distance2({double(x), double(y), double(z)}, h)));
                }
            }
    }
};

void rasterize(const Mesh &mesh, Grid &g, double offset) {
    std::vector<Point> p;
    p.reserve(mesh.vertices.size());
    for (Point v : mesh.vertices)
        p.push_back((v - g.anchor) * (1 / g.step) + Grid::pad);
    const double band = offset + 1.01;
    const int depth = std::clamp(1000000 / (g.nx * g.ny), 1, 16);
    std::vector<std::vector<Index>> slabs((g.nz + depth - 1) / depth);
    size_t entries = 0;
    for (Index i = 0; i < mesh.triangles.size(); ++i) {
        const auto &t = mesh.triangles[i];
        double a = p[t[0]].z, b = p[t[1]].z, c = p[t[2]].z;
        int lo = int(std::min({a, b, c}) - band) / depth;
        int hi = int(std::max({a, b, c}) + band) / depth;
        entries += hi - lo + 1;
        if (entries > 50000000)
            throw std::invalid_argument("Too many triangle slabs. Increase voxel size");
        for (int s = lo; s <= hi; ++s)
            slabs[s].push_back(i);
    }
    std::atomic<int> next{0};
    auto worker = [&] {
        std::vector<int> events(g.nx * g.ny * depth);
        for (;;) {
            int s = next++;
            if (s >= int(slabs.size()))
                break;
            int lo = s * depth, hi = std::min(g.nz, lo + depth);
            std::fill(events.begin(), events.end(), 0);
            for (Index i : slabs[s]) {
                const auto &t = mesh.triangles[i];
                Facet(p[t[0]], p[t[1]], p[t[2]]).sample(g, lo, hi, band, events.data());
            }
            for (int row = 0; row < (hi - lo) * g.ny * g.nx; row += g.nx) {
                float *values = g.field.data() + lo * g.nx * g.ny + row;
                int winding = 0;
                for (int x = 0; x < g.nx; ++x)
                    winding += events[row + x];
                // An unmatched ray through an open sheet cannot define a solid.
                bool solid = winding == 0;
                winding = 0;
                for (int x = 0; x < g.nx; ++x) {
                    winding += events[row + x];
                    float dist = std::sqrt(values[x]);
                    values[x] = float((solid && winding ? -dist : dist) - offset);
                }
            }
        }
    };
    int jobs = std::min({8, int(slabs.size()), std::max(1, int(std::thread::hardware_concurrency())),
                         std::max(1, 16000000 / (g.nx * g.ny * depth))});
    std::vector<std::future<void>> tasks;
    for (int i = 1; i < jobs; ++i)
        tasks.push_back(std::async(std::launch::async, worker));
    worker();
    for (auto &task : tasks)
        task.get();
}

// Build oriented contour loops from the six squares of a cell. On a saddle
// both cells always pair the crossings around the negative corners, so adjacent
// cells cannot disagree. Use a center fan for complex loops to keep diagonals
// off shared faces.
struct Contour {
    int next[24];
    unsigned mask = 0;
    static int edge(int a, int b) {
        int d = a ^ b;
        return std::min(a, b) + (d == 1 ? 0 : d == 2 ? 8 : 16);
    }
    explicit Contour(int inside) {
        const int sides[6][4] = {{0, 4, 6, 2}, {1, 3, 7, 5}, {0, 1, 5, 4},
                                 {2, 6, 7, 3}, {0, 2, 3, 1}, {4, 5, 7, 6}};
        for (auto &side : sides)
            for (int k = 0; k < 4; ++k) {
                auto negative = [&](int i) { return (inside >> side[i % 4]) & 1; };
                if (negative(k) || !negative(k + 1))
                    continue;
                int j = k + 1;
                while (negative(j + 1))
                    ++j;
                int e = edge(side[k], side[(k + 1) % 4]);
                next[e] = edge(side[j % 4], side[(j + 1) % 4]);
                mask |= 1u << e;
            }
    }
};

Mesh extract(const Grid &g) {
    std::vector<Contour> contours;
    contours.reserve(256);
    for (int i = 0; i < 256; ++i)
        contours.emplace_back(i);
    Mesh result;
    const int stride = g.nx * g.ny;
    std::vector<Triangle> cache(2 * stride, Triangle{none, none, none});
    const int delta[3] = {1, g.nx, stride};
    const Point axes[3] = {{1, 0, 0}, {0, 1, 0}, {0, 0, 1}};
    auto add = [&](Point p) {
        if (result.vertices.size() >= 12000000)
            throw std::invalid_argument("Too much output geometry. Increase voxel size");
        result.vertices.push_back(p);
        return Index(result.vertices.size() - 1);
    };
    for (int z = 0; z + 1 < g.nz; ++z) {
        auto top = cache.begin() + ((z + 1) % 2) * stride;
        std::fill(top, top + stride, Triangle{none, none, none});
        for (int y = 0; y + 1 < g.ny; ++y)
            for (int x = 0; x + 1 < g.nx; ++x) {
                const int base = z * stride + y * g.nx + x;
                const float *d = g.field.data() + base;
                auto bits = [&](int i) { return (d[i] < 0) | ((d[i + 1] < 0) << 1); };
                int code = bits(0) | (bits(g.nx) << 2) | (bits(stride) << 4) | (bits(stride + g.nx) << 6);
                const auto &contour = contours[code];
                unsigned mask = contour.mask;
                while (mask) {
                    int first = 0;
                    while (!(mask & (1u << first)))
                        ++first;
                    Index loop[12];
                    int n = 0, e = first;
                    do {
                        int axis = e / 8, corner = e % 8;
                        int dx = corner & 1, dy = (corner >> 1) & 1, dz = (corner >> 2) & 1;
                        int j = dx + dy * g.nx + dz * stride;
                        Index &id = cache[(base + j) % (2 * stride)][axis];
                        if (id == none) {
                            double u = std::clamp(double(d[j]) / (d[j] - d[j + delta[axis]]), .015, .985);
                            Point p = {double(x + dx), double(y + dy), double(z + dz)};
                            id = add(p + axes[axis] * u);
                        }
                        loop[n++] = id;
                        mask &= ~(1u << e);
                        e = contour.next[e];
                    } while (e != first);
                    auto &v = result.vertices;
                    if (n == 3)
                        result.triangles.push_back({loop[0], loop[1], loop[2]});
                    else if (n == 4) {
                        auto a = loop[0], b = loop[1], c = loop[2], f = loop[3];
                        if (norm2(v[a] - v[c]) > norm2(v[b] - v[f])) {
                            a = loop[1];
                            b = loop[2];
                            c = loop[3];
                            f = loop[0];
                        }
                        result.triangles.push_back({a, b, c});
                        result.triangles.push_back({a, c, f});
                    } else {
                        Point avg{};
                        for (int i = 0; i < n; ++i)
                            avg = avg + v[loop[i]];
                        Index center = add(avg * (1. / n));
                        for (int i = 0; i < n; ++i)
                            result.triangles.push_back({center, loop[i], loop[(i + 1) % n]});
                    }
                }
            }
    }
    if (result.triangles.empty())
        throw std::invalid_argument(
            "No sampled surface. Use smaller voxels or a positive offset for open sheets");
    for (Point &p : result.vertices)
        p = (p - Grid::pad) * g.step + g.anchor;
    return result;
}
} // namespace

Mesh remesh(const Mesh &mesh, double voxel_size, double offset) {
    if (!(offset >= 0 && offset <= 1))
        throw std::invalid_argument("Offset must be 0 to 1 voxel");
    Grid grid(validate(mesh), voxel_size);
    rasterize(mesh, grid, offset);
    return extract(grid);
}
} // namespace remi
