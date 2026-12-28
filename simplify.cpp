#include "geometry.h"
#include <cstring>

namespace remi {
namespace {
// Area-integrated squared distance to the original surface planes. Keep the
// accumulated plane set across collapses, including planes of removed faces.
struct Quadric {
    double xx = 0, xy = 0, xz = 0, yy = 0, yz = 0, zz = 0;
    Point b{};
    double c = 0;

    void plane(Point n, Point p, double w) {
        double d = -dot(n, p);
        Point wn = n * w;
        xx += wn.x * n.x;
        xy += wn.x * n.y;
        xz += wn.x * n.z;
        yy += wn.y * n.y;
        yz += wn.y * n.z;
        zz += wn.z * n.z;
        b = b + wn * d;
        c += w * d * d;
    }
    Quadric operator+(const Quadric &q) const {
        return {xx + q.xx, xy + q.xy, xz + q.xz, yy + q.yy, yz + q.yz, zz + q.zz, b + q.b, c + q.c};
    }
    Point mul(Point p) const {
        return {xx * p.x + xy * p.y + xz * p.z, xy * p.x + yy * p.y + yz * p.z,
                xz * p.x + yz * p.y + zz * p.z};
    }
    double error(Point p) const { return std::max(0., dot(mul(p) + b * 2, p) + c); }

    // Regularize only the current solve. On a plane this chooses the midpoint,
    // on a crease it slides along the crease, and corners stay at intersections.
    Point optimal(Point mid, double radius2, double lambda) const {
        Point r = (mul(mid) + b) * (-1);
        double x = xx + lambda, y = yy + lambda, z = zz + lambda;
        double a = y * z - yz * yz, d = xz * yz - xy * z, e = xy * yz - xz * y;
        double det = x * a + xy * d + xz * e;
        if (!(det > 0))
            return mid;
        double f = x * z - xz * xz, g = xz * xy - x * yz, h = x * y - xy * xy;
        Point v = {a * r.x + d * r.y + e * r.z, d * r.x + f * r.y + g * r.z, e * r.x + g * r.y + h * r.z};
        v = v * (1 / det);
        return norm2(v) <= radius2 ? mid + v : mid;
    }
};

struct Vertex {
    Index head = none, revision = 0;
    bool fixed = false, boundary = false, invalid = false;
    Point p{};
    Quadric q;
};
struct Face {
    Triangle v, next;
};
struct Candidate {
    Index keep, remove, revision;
    Point p;
};

// Logarithmic cost buckets keep similar errors together without a heap update
// for every affected edge. There is at most one queued proposal per vertex.
struct Queue {
    static constexpr int count = 4096;
    std::vector<std::vector<Candidate>> bins{count};
    int first = count;

    static int bin(double cost) {
        float key = float(cost);
        uint32_t bits;
        std::memcpy(&bits, &key, sizeof(bits));
        return int(bits >> 19);
    }
    void push(int i, Candidate item) {
        bins[i].push_back(item);
        first = std::min(first, i);
    }
    bool pop(Candidate &item) {
        while (first < count && bins[first].empty())
            ++first;
        if (first == count)
            return false;
        item = bins[first].back();
        bins[first].pop_back();
        return true;
    }
};

class Reducer {
    const Reduction &opt;
    Bounds bounds;
    Point origin;
    std::vector<Vertex> vertices;
    std::vector<Face> faces;
    std::vector<Index> corners;
    Queue queue;
    bool queued = false;
    Index nv = 0, nf = 0;
    static constexpr int maxRing = 96;

    // Intrusive lists of incident face corners. A deleted face is skipped until
    // the next traversal of each of its lists.
    template <class F> void visit(Index id, F fn) {
        Index *link = &vertices[id].head;
        while (*link != none) {
            Index c = *link;
            auto &face = faces[c / 3];
            if (face.v[0] == none)
                *link = face.next[c % 3];
            else {
                link = &face.next[c % 3];
                fn(c, face.v[(c + 1) % 3], face.v[(c + 2) % 3]);
            }
        }
    }

    bool split(Index i, Index j) const {
        for (const auto &layer : opt.uv_layers)
            if (layer[i] != layer[j])
                return true;
        return false;
    }

    void initialize(const Mesh &mesh) {
        std::vector<Point> normals(vertices.size());
        for (Index i = 0; i < vertices.size(); ++i) {
            auto &v = vertices[i];
            v.p = (mesh.vertices[i] - origin) * (1 / bounds.size);
            v.fixed = !opt.locked.empty() && opt.locked[i];
        }
        if (!opt.uv_layers.empty())
            corners.resize(faces.size() * 3);
        for (Index i = 0; i < faces.size(); ++i) {
            auto &face = faces[i];
            face.v = mesh.triangles[i];
            Point a = vertices[face.v[0]].p, b = vertices[face.v[1]].p, c = vertices[face.v[2]].p;
            Point n = cross(b - a, c - a);
            double area = std::sqrt(norm2(n));
            // Coincident endpoints are common on extracted grids. Dropping
            // their faces before collapsing the zero-length edge tears a hole.
            if (face.v[0] == face.v[1] || face.v[0] == face.v[2] || face.v[1] == face.v[2]) {
                face.v[0] = none;
                continue;
            }
            ++nf;
            for (Index k = 0; k < 3; ++k) {
                Index id = face.v[k];
                auto &v = vertices[id];
                Index corner = i * 3 + k;
                if (!corners.empty()) {
                    corners[corner] = corner;
                    if (v.head != none && split(corner, v.head))
                        v.fixed = true;
                }
                face.next[k] = v.head;
                v.head = corner;
                if (area > 0)
                    v.q.plane(n * (1 / area), a, area);
                normals[id] = normals[id] + n;
            }
        }
        if (!nf)
            throw std::invalid_argument("Mesh has no non-degenerate triangles");
        Point eye = (opt.eye - origin) * (1 / bounds.size);
        for (Index i = 0; i < vertices.size(); ++i) {
            auto &v = vertices[i];
            if (v.head == none)
                continue;
            ++nv;
            // Normal cancellation measures local detail independently of the
            // units and triangle count. Apply importance before any merging.
            auto &q = v.q;
            double variance =
                std::max(0., 1 - std::sqrt(norm2(normals[i])) / std::max(1e-30, q.xx + q.yy + q.zz));
            double w = 1 + opt.detail * std::min(3., 4 * std::sqrt(variance));
            if (!opt.importance.empty())
                w *= opt.importance[i];
            if (opt.distance_power > 0)
                w *= std::pow(std::clamp(norm2(v.p - eye), 1e-5, 1e8), -opt.distance_power);
            q.xx *= w;
            q.xy *= w;
            q.xz *= w;
            q.yy *= w;
            q.yz *= w;
            q.zz *= w;
            q.b = q.b * w;
            q.c *= w;
            // Match outgoing and incoming half-edges. Pin malformed fans,
            // constrain open contours to their supporting boundary planes.
            Index out[maxRing], in[maxRing];
            int n = 0;
            visit(i, [&](Index, Index j, Index k) {
                if (n == maxRing) {
                    v.invalid = true;
                    return;
                }
                out[n] = j;
                in[n] = k;
                ++n;
            });
            int gaps = 0;
            for (int j = 0; j < n; ++j) {
                int matches = 0;
                for (int k = 0; k < n; ++k) {
                    if (out[j] == in[k])
                        ++matches;
                    if (j < k && (out[j] == out[k] || in[j] == in[k]))
                        v.invalid = true;
                }
                if (!matches) {
                    ++gaps;
                    v.boundary = true;
                    if (opt.lock_boundaries)
                        v.fixed = true;
                    Point edge = vertices[out[j]].p - v.p;
                    Point plane = cross(edge, cross(edge, vertices[in[j]].p - v.p));
                    double s = std::sqrt(norm2(plane));
                    if (s > 0)
                        q.plane(plane * (1 / s), v.p, 64 * w * norm2(edge));
                }
            }
            if (gaps > 1)
                v.invalid = true;
        }
    }

    // A proposal always keeps i. Recomputing a stale proposal may discover
    // cheaper new neighbours. Filter all neighbours only after a failed check.
    void propose(Index i, bool check = false) {
        const auto &a = vertices[i];
        if (a.invalid)
            return;
        Candidate best{};
        double cost = std::numeric_limits<double>::infinity();
        visit(i, [&](Index, Index j, Index k) {
            auto attempt = [&](Index id) {
                const auto &b = vertices[id];
                if (b.invalid || b.fixed || (b.boundary && !a.boundary))
                    return;
                Quadric q = a.q + b.q;
                double length2 = norm2(a.p - b.p);
                double lambda = (q.xx + q.yy + q.zz) * 0.00006;
                Point p = a.p;
                if (!a.fixed && corners.empty() && a.boundary == b.boundary)
                    p = q.optimal((a.p + b.p) * .5, .5625 * length2, lambda);
                double value = length2 == 0 ? 0 : q.error(p) + lambda * length2;
                if (value >= cost)
                    return;
                Candidate c{i, id, b.revision, p};
                if (check && !valid(c))
                    return;
                cost = value;
                best = c;
            };
            attempt(j);
            if (a.boundary)
                attempt(k);
        });
        if (std::isfinite(cost))
            queue.push(Queue::bin(cost), best);
    }

    bool uv_ok(const Reduction::UVLayer &u, Index c, Index replacement) const {
        auto a = u[corners[c]], b = u[corners[c / 3 * 3 + (c + 1) % 3]],
             d = u[corners[c / 3 * 3 + (c + 2) % 3]];
        auto area = [&](auto x) {
            return (double(b[0]) - x[0]) * (double(d[1]) - x[1]) -
                   (double(b[1]) - x[1]) * (double(d[0]) - x[0]);
        };
        double old = area(a), next = area(u[replacement]);
        return old == 0 || next * old > 1e-4 * old * old;
    }

    bool valid(const Candidate &edge, Index *uv_source = nullptr) {
        Index i = edge.keep, j = edge.remove;
        Index neighbours[maxRing * 2], opposite[2] = {none, none};
        int count = 0, shared = 0, degree = 0;
        Index uv = none;
        bool ok = true;
        auto check_face = [&](Index id, Index a, Index b) {
            Point x = vertices[a].p, y = vertices[b].p;
            Point old = cross(x - vertices[id].p, y - vertices[id].p);
            Point next = cross(x - edge.p, y - edge.p);
            // Reject inversions, near-zero areas, and severely folded triangles.
            double align = dot(old, next);
            if (align <= .005 * norm2(old) || align * align < .04 * norm2(old) * norm2(next))
                ok = false;
        };
        visit(i, [&](Index c, Index a, Index b) {
            if (++degree > maxRing) {
                ok = false;
                return;
            }
            neighbours[count++] = a;
            if (vertices[i].boundary)
                neighbours[count++] = b;
            if (a == j || b == j) {
                if (shared == 2) {
                    ok = false;
                    return;
                }
                opposite[shared++] = a == j ? b : a;
                if (!corners.empty()) {
                    if (uv != none && split(uv, corners[c]))
                        ok = false;
                    uv = corners[c];
                }
            } else
                check_face(i, a, b);
        });
        if (!ok || !shared || (shared == 1) != (vertices[i].boundary && vertices[j].boundary))
            return false;
        // The intersection of both vertex links must be exactly the link of
        // their edge. Also reject the final collapse of a tetrahedron.
        auto extra = [&](Index id) {
            if (id == opposite[0] || id == opposite[1])
                return false;
            for (int k = 0; k < count; ++k)
                if (neighbours[k] == id)
                    return true;
            return false;
        };
        bool cap = false;
        visit(j, [&](Index c, Index a, Index b) {
            ++degree;
            if (a == i || b == i)
                return;
            if (extra(a) || extra(b))
                ok = false;
            if ((a == opposite[0] && b == opposite[1]) || (a == opposite[1] && b == opposite[0]))
                cap = true;
            for (const auto &layer : opt.uv_layers)
                if (!uv_ok(layer, c, uv)) {
                    ok = false;
                    break;
                }
            check_face(j, a, b);
        });
        if (cap)
            visit(i, [&](Index, Index a, Index b) {
                if ((a == opposite[0] && b == opposite[1]) || (a == opposite[1] && b == opposite[0]))
                    ok = false;
            });
        if (uv_source)
            *uv_source = uv;
        return ok && degree > 2 * shared && degree - 2 * shared <= maxRing;
    }

    void collapse(const Candidate &edge, Index uv) {
        Vertex &a = vertices[edge.keep];
        Vertex &b = vertices[edge.remove];
        a.p = edge.p;
        a.q = a.q + b.q;
        ++a.revision;
        Index c = b.head;
        while (c != none) {
            auto &f = faces[c / 3];
            Index next = f.next[c % 3];
            if (f.v[0] != none) {
                if (f.v[(c + 1) % 3] == edge.keep || f.v[(c + 2) % 3] == edge.keep) {
                    f.v[0] = none;
                    --nf;
                } else {
                    f.v[c % 3] = edge.keep;
                    f.next[c % 3] = a.head;
                    a.head = c;
                    if (!corners.empty())
                        corners[c] = uv;
                }
            }
            c = next;
        }
        b.head = none;
        --nv;
    }

  public:
    Reducer(const Mesh &mesh, const Reduction &options)
        : opt(options), bounds(validate(mesh)), origin(bounds.lo + (bounds.hi - bounds.lo) * .5),
          vertices(mesh.vertices.size()), faces(mesh.triangles.size()) {
        if (!(opt.detail >= 0 && opt.detail <= 10 && opt.distance_power >= 0 && opt.distance_power <= 2) ||
            !finite(opt.eye))
            throw std::invalid_argument("Invalid detail or eye parameters");
        if ((!opt.importance.empty() && opt.importance.size() != vertices.size()) ||
            (!opt.locked.empty() && opt.locked.size() != vertices.size()))
            throw std::invalid_argument("Attribute length does not match mesh");
        for (float w : opt.importance)
            if (!(w > 0 && std::isfinite(w)))
                throw std::invalid_argument("Expected positive finite importance");
        for (const auto &layer : opt.uv_layers) {
            if (layer.size() != faces.size() * 3)
                throw std::invalid_argument("Expected one UV pair per face corner");
            for (auto uv : layer)
                if (!std::isfinite(uv[0]) || !std::isfinite(uv[1]))
                    throw std::invalid_argument("Non-finite UV");
        }
        initialize(mesh);
    }

    Result run(Index vertex_limit, Index triangle_limit) {
        auto reached = [&] { return vertex_limit ? nv <= vertex_limit : nf <= triangle_limit; };
        if (!queued && !reached()) {
            for (Index i = 0; i < vertices.size(); ++i)
                propose(i);
            queued = true;
        }
        Candidate c;
        while (!reached() && queue.pop(c)) {
            if (vertices[c.keep].head == none)
                continue;
            if (vertices[c.remove].head == none || vertices[c.remove].revision != c.revision) {
                propose(c.keep);
                continue;
            }
            Index uv = none;
            if (!valid(c, &uv)) {
                propose(c.keep, true);
                continue;
            }
            collapse(c, uv);
            propose(c.keep);
        }
        Result r;
        r.reached = reached();
        r.mesh.vertices.reserve(nv);
        r.mesh.triangles.reserve(nf);
        std::vector<Index> ids(vertices.size(), none);
        for (Index i = 0; i < faces.size(); ++i) {
            Triangle t = faces[i].v;
            if (t[0] == none)
                continue;
            for (Index k = 0; k < 3; ++k) {
                Index v = t[k];
                if (ids[v] == none) {
                    ids[v] = Index(r.mesh.vertices.size());
                    r.mesh.vertices.push_back(vertices[v].p * bounds.size + origin);
                    r.source_vertices.push_back(v);
                }
                t[k] = ids[v];
                if (!corners.empty())
                    r.source_corners.push_back(corners[3 * i + k]);
            }
            r.mesh.triangles.push_back(t);
            r.source_triangles.push_back(i);
        }
        return r;
    }
};
} // namespace
Result simplify(const Mesh &mesh, const Reduction &options) {
    if ((!options.vertices) == (!options.triangles) || (options.vertices && options.vertices < 3))
        throw std::invalid_argument("Set one target: at least three vertices or one triangle");
    return Reducer(mesh, options).run(options.vertices, options.triangles);
}

std::vector<Result> lods(const Mesh &mesh, const std::vector<Index> &targets, const Reduction &options) {
    if (targets.empty() || targets.back() == 0 || !std::is_sorted(targets.rbegin(), targets.rend()) ||
        options.vertices || options.triangles)
        throw std::invalid_argument("Provide positive triangle targets in descending order");
    // Snapshot one collapse sequence without rebuilding adjacency, weights or the queue.
    Reducer reducer(mesh, options);
    std::vector<Result> results;
    results.reserve(targets.size());
    for (Index target : targets)
        results.push_back(reducer.run(0, target));
    return results;
}
} // namespace remi
