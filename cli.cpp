#include "remesh.h"
#include <chrono>
#include <cmath>
#include <cstdlib>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <limits>
#include <stdexcept>
#include <string>

namespace {
using namespace remi;
using Clock = std::chrono::steady_clock;

double number(const char *&p) {
    char *end;
    double v = std::strtod(p, &end);
    if (p == end || !std::isfinite(v))
        throw std::invalid_argument("Invalid number");
    p = end;
    return v;
}

// Geometry-only OBJ, with negative indices and fan triangulation for convex faces.
Mesh read_obj(const char *path) {
    std::ifstream input(path);
    if (!input)
        throw std::runtime_error("Cannot open input OBJ");
    Mesh m;
    std::string line;
    while (std::getline(input, line)) {
        auto first = line.find_first_not_of(" \t");
        if (first == std::string::npos)
            continue;
        const char *p = line.c_str() + first;
        if (p[1] != ' ' && p[1] != '\t')
            continue;
        char kind = *p++;
        if (kind == 'v')
            m.vertices.push_back({number(p), number(p), number(p)});
        if (kind != 'f')
            continue;
        Index a = 0, b = 0;
        int n = 0;
        for (;;) {
            while (*p == ' ' || *p == '\t')
                ++p;
            if (!*p || *p == '\r' || *p == '#')
                break;
            char *end;
            int64_t value = std::strtoll(p, &end, 10);
            if (value == 0 || end == p ||
                (*end && *end != '/' && *end != ' ' && *end != '\t' && *end != '\r'))
                throw std::invalid_argument("Invalid face index");
            int64_t id = value < 0 ? int64_t(m.vertices.size()) + value : value - 1;
            if (id < 0 || uint64_t(id) >= m.vertices.size())
                throw std::invalid_argument("Face index out of bounds");
            if (n == 0)
                a = Index(id);
            if (n >= 2)
                m.triangles.push_back({a, b, Index(id)});
            b = Index(id);
            ++n;
            p = end;
            while (*p && *p != ' ' && *p != '\t')
                ++p;
        }
        if (n < 3)
            throw std::invalid_argument("Face has fewer than three corners");
    }
    if (input.bad())
        throw std::runtime_error("Failed to read OBJ");
    return m;
}

void write_obj(const char *path, const Mesh &m) {
    std::ofstream out(path);
    out.exceptions(std::ios::failbit | std::ios::badbit);
    out << std::setprecision(17);
    for (Point p : m.vertices)
        out << "v " << p.x << " " << p.y << " " << p.z << "\n";
    for (const auto &t : m.triangles)
        out << "f " << t[0] + 1 << " " << t[1] + 1 << " " << t[2] + 1 << "\n";
    out.close();
}
} // namespace

int main(int argc, char **argv) try {
    if (argc < 4) {
        std::cerr
            << "remi-remesh input.obj output.obj [--voxel SIZE [--offset 0..1]]\n"
            << "  [--vertices N | --triangles N] [--detail 0..10] [--eye X Y Z [--distance-power 0..2]]\n";
        return argc == 2 && std::string(argv[1]) == "--help" ? 0 : 1;
    }
    Reduction options;
    double voxel = 0, offset = 0;
    bool eye = false, power = false;
    for (int i = 3; i < argc; ++i) {
        std::string key = argv[i];
        auto arg = [&]() {
            if (++i == argc)
                throw std::invalid_argument("Missing value for " + key);
            const char *p = argv[i];
            double v = number(p);
            if (*p)
                throw std::invalid_argument("Invalid value for " + key);
            return v;
        };
        auto count = [&]() {
            double v = arg();
            if (v != std::floor(v) || v < 1 || v > std::numeric_limits<Index>::max())
                throw std::invalid_argument("Invalid budget");
            return Index(v);
        };
        if (key == "--voxel") {
            voxel = arg();
            if (voxel <= 0)
                throw std::invalid_argument("Voxel size must be positive");
        } else if (key == "--offset")
            offset = arg();
        else if (key == "--vertices")
            options.vertices = count();
        else if (key == "--triangles")
            options.triangles = count();
        else if (key == "--detail")
            options.detail = arg();
        else if (key == "--eye") {
            options.eye = {arg(), arg(), arg()};
            eye = true;
        } else if (key == "--distance-power") {
            options.distance_power = arg();
            power = true;
        } else
            throw std::invalid_argument("Unknown option " + key);
    }
    bool reduce = options.vertices || options.triangles;
    if ((!voxel && (!reduce || offset)) || (power && !eye) || (!reduce && eye))
        throw std::invalid_argument("Invalid option combination. See --help");
    if (eye && !power)
        options.distance_power = 1;
    if (std::ifstream(argv[2]))
        throw std::runtime_error("Output already exists");
    auto start = Clock::now();
    auto mesh = read_obj(argv[1]);
    size_t input = mesh.vertices.size();
    auto t = Clock::now();
    if (voxel)
        mesh = remesh(mesh, voxel, offset);
    bool reached = true;
    if (reduce) {
        auto r = simplify(mesh, options);
        reached = r.reached;
        mesh = std::move(r.mesh);
    }
    auto end = Clock::now();
    write_obj(argv[2], mesh);
    std::cout << "Input " << input << " vertices, output " << mesh.vertices.size() << " vertices, "
              << mesh.triangles.size() << " triangles. Geometry "
              << std::chrono::duration<double>(end - t).count() << " s, total "
              << std::chrono::duration<double>(Clock::now() - start).count() << " s\n";
    if (!reached)
        std::cerr << "Constraints prevented reaching the requested budget. Saved the best safe result.\n";
    return reached ? 0 : 2;
} catch (const std::exception &e) {
    std::cerr << "remi-remesh: " << e.what() << "\n";
    return 1;
}
