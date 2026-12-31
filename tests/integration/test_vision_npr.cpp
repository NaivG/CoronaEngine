// GPU regression and iGPU benchmark for the NPR ("npr") integrator.
//
//   test-vision-npr --self-test
//   test-vision-npr --benchmark <output-dir> [--res 1280x720,1920x1080] [--frames 16] [--compare-pt]
//
// The benchmark fixture is intentionally small and dependency-free so it can be
// run on integrated GPUs without importing character assets. It writes PPM
// snapshots and a JSON report containing timings, device tracing mode and
// image statistics.
#include "../support/vision_test_scene.h"

#include "base/mgr/global.h"
#include "base/mgr/pipeline.h"
#include "base/sensor/sensor.h"
#include "gpu_runtime/runtime.h"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <limits>
#include <numeric>
#include <sstream>
#include <stdexcept>
#include <string>
#include <string_view>
#include <system_error>
#include <vector>

namespace fs = std::filesystem;
using namespace vision;
using namespace ocarina;

namespace {

void expect(bool condition, const char* message) {
    if (!condition) throw std::runtime_error(message);
}

// ---------------------------------------------------------------------------
// Procedural OBJ fixture (a tiny "anime test shot": orb, cube, pillar, wall).
// ---------------------------------------------------------------------------
struct ObjWriter {
    std::vector<std::array<float, 3>> positions;
    std::vector<std::array<float, 3>> normals;
    std::vector<std::array<float, 2>> uvs;
    std::vector<std::array<int, 3>> faces;

    void vertex(float x, float y, float z, float nx, float ny, float nz, float u, float v) {
        positions.push_back({x, y, z});
        normals.push_back({nx, ny, nz});
        uvs.push_back({u, v});
    }

    // Emits four fresh vertices + two triangles. Winding follows the supplied
    // outward normal; the path/NPR tracer also handles both faces.
    void quad(const std::array<float, 3>& p0, const std::array<float, 3>& p1,
              const std::array<float, 3>& p2, const std::array<float, 3>& p3,
              const std::array<float, 3>& n) {
        const int base = static_cast<int>(positions.size());
        vertex(p0[0], p0[1], p0[2], n[0], n[1], n[2], 0.f, 0.f);
        vertex(p1[0], p1[1], p1[2], n[0], n[1], n[2], 1.f, 0.f);
        vertex(p2[0], p2[1], p2[2], n[0], n[1], n[2], 1.f, 1.f);
        vertex(p3[0], p3[1], p3[2], n[0], n[1], n[2], 0.f, 1.f);
        faces.push_back({base + 1, base + 2, base + 3});
        faces.push_back({base + 1, base + 3, base + 4});
    }

    void tri(const std::array<float, 3>& p0, const std::array<float, 3>& p1,
             const std::array<float, 3>& p2, const std::array<float, 3>& n0,
             const std::array<float, 3>& n1, const std::array<float, 3>& n2,
             const std::array<float, 2>& uv0, const std::array<float, 2>& uv1,
             const std::array<float, 2>& uv2) {
        const int base = static_cast<int>(positions.size());
        positions.push_back(p0); normals.push_back(n0); uvs.push_back(uv0);
        positions.push_back(p1); normals.push_back(n1); uvs.push_back(uv1);
        positions.push_back(p2); normals.push_back(n2); uvs.push_back(uv2);
        faces.push_back({base + 1, base + 2, base + 3});
    }

    void write(const fs::path& path) const {
        std::ofstream out(path);
        if (!out) throw std::runtime_error("failed to write fixture OBJ");
        out << std::setprecision(9);
        for (const auto& p : positions) out << "v " << p[0] << ' ' << p[1] << ' ' << p[2] << '\n';
        for (const auto& uv : uvs) out << "vt " << uv[0] << ' ' << uv[1] << '\n';
        for (const auto& n : normals) out << "vn " << n[0] << ' ' << n[1] << ' ' << n[2] << '\n';
        for (const auto& f : faces) {
            out << "f " << f[0] << '/' << f[0] << '/' << f[0] << ' '
                << f[1] << '/' << f[1] << '/' << f[1] << ' '
                << f[2] << '/' << f[2] << '/' << f[2] << '\n';
        }
    }
};

ObjWriter make_quad_mesh(const std::array<float, 3>& p0, const std::array<float, 3>& p1,
                         const std::array<float, 3>& p2, const std::array<float, 3>& p3,
                         const std::array<float, 3>& n) {
    ObjWriter writer;
    writer.quad(p0, p1, p2, p3, n);
    return writer;
}

ObjWriter make_sphere_mesh(float cx, float cy, float cz, float radius, int slices = 48, int stacks = 24) {
    ObjWriter writer;
    const float pi = 3.14159265358979323846f;
    auto point = [&](int stack, int slice) {
        const float theta = pi * static_cast<float>(stack) / static_cast<float>(stacks);
        const float phi = 2.f * pi * static_cast<float>(slice) / static_cast<float>(slices);
        const float nx = std::sin(theta) * std::cos(phi);
        const float ny = std::cos(theta);
        const float nz = std::sin(theta) * std::sin(phi);
        return std::array<float, 3>{cx + radius * nx, cy + radius * ny, cz + radius * nz};
    };
    auto normal = [&](int stack, int slice) {
        const float theta = pi * static_cast<float>(stack) / static_cast<float>(stacks);
        const float phi = 2.f * pi * static_cast<float>(slice) / static_cast<float>(slices);
        return std::array<float, 3>{std::sin(theta) * std::cos(phi), std::cos(theta),
                                    std::sin(theta) * std::sin(phi)};
    };
    for (int st = 0; st < stacks; ++st) {
        for (int sl = 0; sl < slices; ++sl) {
            const int base = static_cast<int>(writer.positions.size());
            const int s0 = sl, s1 = sl + 1, t0 = st, t1 = st + 1;
            const float u0 = static_cast<float>(s0) / slices, u1 = static_cast<float>(s1) / slices;
            const float v0 = static_cast<float>(t0) / stacks, v1 = static_cast<float>(t1) / stacks;
            auto add = [&](int t, int s, float u, float v) {
                const auto p = point(t, s);
                const auto n = normal(t, s);
                writer.positions.push_back(p); writer.normals.push_back(n); writer.uvs.push_back({u, v});
            };
            // Skip degenerate pole triangles.
            if (st != 0) {
                add(t0, s0, u0, v0); add(t0, s1, u1, v0); add(t1, s1, u1, v1);
                writer.faces.push_back({base + 1, base + 2, base + 3});
            }
            if (st != stacks - 1) {
                const int base2 = static_cast<int>(writer.positions.size());
                add(t0, s0, u0, v0); add(t1, s1, u1, v1); add(t1, s0, u0, v1);
                writer.faces.push_back({base2 + 1, base2 + 2, base2 + 3});
            }
        }
    }
    return writer;
}

ObjWriter make_box_mesh(float cx, float cy, float cz, float hx, float hy, float hz, float yaw_degrees = 0.f) {
    ObjWriter writer;
    const float yaw = yaw_degrees * 3.14159265358979323846f / 180.f;
    const float c = std::cos(yaw), s = std::sin(yaw);
    auto rot = [&](float x, float y, float z) {
        return std::array<float, 3>{cx + c * x + s * z, cy + y, cz - s * x + c * z};
    };
    auto rotn = [&](float x, float y, float z) {
        return std::array<float, 3>{c * x + s * z, y, -s * x + c * z};
    };
    const std::array<float, 3> px = rotn(1, 0, 0), nx = rotn(-1, 0, 0);
    const std::array<float, 3> py = rotn(0, 1, 0), ny = rotn(0, -1, 0);
    const std::array<float, 3> pz = rotn(0, 0, 1), nz = rotn(0, 0, -1);
    writer.quad(rot(hx, -hy, -hz), rot(hx, -hy, hz), rot(hx, hy, hz), rot(hx, hy, -hz), px);
    writer.quad(rot(-hx, -hy, hz), rot(-hx, -hy, -hz), rot(-hx, hy, -hz), rot(-hx, hy, hz), nx);
    writer.quad(rot(-hx, hy, hz), rot(-hx, hy, -hz), rot(hx, hy, -hz), rot(hx, hy, hz), py);
    writer.quad(rot(-hx, -hy, -hz), rot(-hx, -hy, hz), rot(hx, -hy, hz), rot(hx, -hy, -hz), ny);
    writer.quad(rot(-hx, -hy, hz), rot(hx, -hy, hz), rot(hx, hy, hz), rot(-hx, hy, hz), pz);
    writer.quad(rot(hx, -hy, -hz), rot(-hx, -hy, -hz), rot(-hx, hy, -hz), rot(hx, hy, -hz), nz);
    return writer;
}

fs::path create_fixture() {
    const auto stamp = std::chrono::steady_clock::now().time_since_epoch().count();
    const fs::path dir = fs::temp_directory_path() / ("corona_npr_fixture_" + std::to_string(stamp));
    fs::create_directories(dir);

    // Kept inside one 16-unit SDF clipmap level (world radius < 8) so the
    // forced-software benchmark uses the compact, camera-independent field.
    make_quad_mesh({-4.8f, 0.f, -4.8f}, {-4.8f, 0.f, 4.8f}, {4.8f, 0.f, 4.8f}, {4.8f, 0.f, -4.8f},
                   {0.f, 1.f, 0.f}).write(dir / "floor.obj");
    make_quad_mesh({-3.6f, 0.f, -1.92f}, {3.6f, 0.f, -1.92f}, {3.6f, 1.16f, -1.92f}, {-3.6f, 1.16f, -1.92f},
                   {0.f, 0.f, 1.f}).write(dir / "wall.obj");
    make_sphere_mesh(-0.06f, 0.46f, 0.f, 0.46f).write(dir / "orb.obj");
    make_box_mesh(-0.94f, 0.34f, 0.14f, 0.34f, 0.34f, 0.34f, 28.f).write(dir / "cube.obj");
    make_box_mesh(0.94f, 0.58f, -0.36f, 0.22f, 0.58f, 0.22f, 12.f).write(dir / "pillar.obj");
    return dir;
}

struct TempFixture {
    fs::path path{create_fixture()};
    TempFixture() = default;
    ~TempFixture() {
        std::error_code error;
        fs::remove_all(path, error);
    }
    TempFixture(const TempFixture&) = delete;
    TempFixture& operator=(const TempFixture&) = delete;
};

DataWrap build_scene(uint2 resolution, const std::string& integrator_type = "npr",
                     const DataWrap& integrator_param = DataWrap::object(),
                     const std::string& lighting = "sun_env", bool metallic = false) {
    std::string light_json;
    if (lighting == "sun_env") {
        light_json = R"(
          {"type":"directional","param":{"direction":[0.66,-0.56,-0.32],
            "color":[3.4,2.9,2.4],"scale":1.0}},
          {"type":"spherical","param":{"color":[0.28,0.40,0.66],"scale":1.0}}
        )";
    } else if (lighting == "env_only") {
        light_json = R"({"type":"spherical","param":{"color":[0.55,0.62,0.75],"scale":1.0}})";
    } else if (lighting == "sun_only") {
        light_json = R"(
          {"type":"directional","param":{"direction":[0.66,-0.56,-0.32],
            "color":[3.4,2.9,2.4],"scale":1.0}}
        )";
    }
    const std::string json = std::string(R"({
      "scene": {
        "camera": {"type":"thin_lens","param":{
          "fov_y":35,"lens_radius":0,"filter":{"type":"box"},
          "transform":{"type":"look_at","param":{
            "position":[1.96,1.1,2.88],"target_pos":[-0.04,0.66,-0.32],"up":[0,1,0]}}}},
        "materials": [
          {"type":"principled_bsdf","name":"floor","param":{"color":[0.62,0.52,0.38],"roughness":0.85,"subsurface_weight":0.0,"spec_tint":[0.10,0.10,0.10]}},
          {"type":"principled_bsdf","name":"wall","param":{"color":[0.18,0.23,0.58],"roughness":0.9,"subsurface_weight":0.0,"spec_tint":[0.05,0.05,0.05]}},
          {"type":"principled_bsdf","name":"orb","param":{"color":[0.90,0.13,0.045],"roughness":0.35,"subsurface_weight":0.0,"spec_tint":[0.50,0.50,0.50]}},
          {"type":"principled_bsdf","name":"cube","param":{"color":[0.035,0.36,0.42],"roughness":0.6,"subsurface_weight":0.0,"spec_tint":[0.25,0.25,0.25]}},
          {"type":"principled_bsdf","name":"pillar","param":{"color":[0.94,0.60,0.08],"roughness":0.55,"subsurface_weight":0.0,"spec_tint":[0.35,0.35,0.35]}}
        ],
        "shapes": [
          {"type":"model","param":{"fn":"floor.obj","material":"floor","normalize_to_unit_bounds":false}},
          {"type":"model","param":{"fn":"wall.obj","material":"wall","normalize_to_unit_bounds":false}},
          {"type":"model","param":{"fn":"orb.obj","material":"orb","normalize_to_unit_bounds":false}},
          {"type":"model","param":{"fn":"cube.obj","material":"cube","normalize_to_unit_bounds":false}},
          {"type":"model","param":{"fn":"pillar.obj","material":"pillar","normalize_to_unit_bounds":false}}
        ],
        "lights": [)" + light_json + R"(]
      },
      "render": {
        "sampler": {"type":"independent","param":{"spp":1}},
        "light_sampler": {"type":"uniform"},
        "integrator": {"type":"npr","param":{}}
      },
      "pipeline": {"type":"fixed","param":{"frame_buffer":{"type":"normal","param":{
        "resolution":[)" + std::to_string(resolution.x) + "," + std::to_string(resolution.y) + R"(],
        "accumulation":false,"tone_mapper":{"type":"linear"},"exposure":1.0}}}},
      "output": {"spp":0,"save_exit":false,"denoise":false,"fn":"unused.png"}
    })");
    DataWrap scene = DataWrap::parse(json);
    scene["render"]["integrator"]["type"] = integrator_type;
    scene["render"]["integrator"]["param"] = integrator_param;
    if (metallic) {
        auto& materials = scene["scene"]["materials"];
        for (size_t i = 0; i < materials.size(); ++i) materials[i]["param"]["metallic"] = 1.0f;
    }
    return scene;
}

DataWrap npr_params(std::initializer_list<std::pair<const char*, DataWrap>> overrides = {}) {
    DataWrap param = DataWrap::object();
    for (const auto& [key, value] : overrides) param[key] = value;
    return param;
}

void apply_override(DataWrap& param, const std::string& item) {
    const auto eq = item.find('=');
    if (eq == std::string::npos) throw std::runtime_error("--param expects key=value");
    const std::string key = item.substr(0, eq);
    const std::string value = item.substr(eq + 1);
    if (value == "true" || value == "false") {
        param[key] = value == "true";
    } else if (value.find_first_of(".eE") == std::string::npos) {
        param[key] = static_cast<int>(std::stoi(value));
    } else {
        param[key] = std::stof(value);
    }
}

// ---------------------------------------------------------------------------
// Pipeline driving and measurement.
// ---------------------------------------------------------------------------
SP<Pipeline> create_pipeline(const DataWrap& scene_config, const fs::path& fixture) {
    auto pipeline = Corona::Tests::make_vision_test_pipeline(scene_config, fixture);
    if (!pipeline) throw std::runtime_error("NPR pipeline creation failed");
    expect(pipeline->renderer().integrator()->impl_type() ==
               scene_config["render"]["integrator"]["type"].get<std::string>(),
           "integrator plugin did not load");
    pipeline->set_output_denoise(false);
    pipeline->prepare();
    pipeline->frame_buffer()->prepare_view_texture();
    pipeline->upload_data();
    return pipeline;
}

struct ImageData {
    uint2 resolution{};
    std::vector<float4> linear;
    std::vector<float4> display;  // final_picture; sRGB-encoded when output fn is not EXR/HDR
};

void download_image(Pipeline& pipeline, ImageData& image) {
    image.resolution = pipeline.resolution();
    const size_t count = static_cast<size_t>(image.resolution.x) * image.resolution.y;
    image.linear.resize(count);
    image.display.resize(count);
    pipeline.stream() << pipeline.frame_buffer()->rt_buffer().device_buffer().download(image.linear.data())
                      << synchronize() << commit();
    pipeline.final_picture(pipeline.output_desc(), image.display.data());
}

void render_warmup(Pipeline& pipeline, int frames) {
    for (int i = 0; i < frames; ++i) {
        pipeline.upload_data();
        pipeline.display(1.0 / 60.0);
    }
    pipeline.stream() << synchronize() << commit();
}

ImageData render_and_download(Pipeline& pipeline, int frames, int* measured_frames = nullptr) {
    for (int i = 0; i < frames; ++i) {
        pipeline.upload_data();
        pipeline.display(1.0 / 60.0);
    }
    if (measured_frames) *measured_frames += frames;
    pipeline.stream() << synchronize() << commit();
    ImageData image;
    download_image(pipeline, image);
    return image;
}

struct ImageStats {
    float mean_luma{};
    float std_luma{};
    float mean_saturation{};
    float min_luma{1.f};
    float max_luma{};
    float dark_fraction{};
    size_t valid_pixels{};
};

ImageStats image_stats(const ImageData& image) {
    ImageStats stats;
    std::vector<float> lumas;
    lumas.reserve(image.display.size());
    double sum = 0.0, sum2 = 0.0, sat = 0.0;
    for (const auto& p : image.display) {
        if (!std::isfinite(p.x) || !std::isfinite(p.y) || !std::isfinite(p.z)) {
            throw std::runtime_error("non-finite output pixel");
        }
        const float r = std::clamp(p.x, 0.f, 1.f), g = std::clamp(p.y, 0.f, 1.f), b = std::clamp(p.z, 0.f, 1.f);
        const float l = 0.2126f * r + 0.7152f * g + 0.0722f * b;
        const float mx = std::max({r, g, b}), mn = std::min({r, g, b});
        lumas.push_back(l);
        sum += l; sum2 += static_cast<double>(l) * l;
        sat += mx > 1e-4f ? (mx - mn) / mx : 0.f;
        stats.min_luma = std::min(stats.min_luma, l);
        stats.max_luma = std::max(stats.max_luma, l);
        stats.valid_pixels++;
    }
    const double n = static_cast<double>(lumas.size());
    stats.mean_luma = static_cast<float>(sum / n);
    stats.std_luma = static_cast<float>(std::sqrt(std::max(0.0, sum2 / n - stats.mean_luma * stats.mean_luma)));
    stats.mean_saturation = static_cast<float>(sat / n);
    for (float l : lumas) stats.dark_fraction += l < 0.10f ? 1.f : 0.f;
    stats.dark_fraction /= static_cast<float>(lumas.size());
    return stats;
}

double mean_abs_diff(const ImageData& a, const ImageData& b) {
    expect(a.linear.size() == b.linear.size(), "image sizes differ");
    double sum = 0.0;
    for (size_t i = 0; i < a.linear.size(); ++i) {
        sum += std::abs(a.linear[i].x - b.linear[i].x) + std::abs(a.linear[i].y - b.linear[i].y) +
               std::abs(a.linear[i].z - b.linear[i].z);
    }
    return sum / (3.0 * static_cast<double>(a.linear.size()));
}

struct DiffStats {
    double mean_abs{};
    float changed_fraction{};  // pixels with any channel difference > 0.05 (linear)
    float signed_luma_delta{}; // mean(luma_b - luma_a), linear
};

DiffStats diff_stats(const ImageData& a, const ImageData& b) {
    expect(a.linear.size() == b.linear.size(), "image sizes differ");
    DiffStats stats;
    double sum = 0.0, luma_delta = 0.0;
    size_t changed = 0;
    for (size_t i = 0; i < a.linear.size(); ++i) {
        const auto& pa = a.linear[i];
        const auto& pb = b.linear[i];
        const float dx = std::abs(pa.x - pb.x), dy = std::abs(pa.y - pb.y), dz = std::abs(pa.z - pb.z);
        sum += dx + dy + dz;
        const float la = 0.2126f * pa.x + 0.7152f * pa.y + 0.0722f * pa.z;
        const float lb = 0.2126f * pb.x + 0.7152f * pb.y + 0.0722f * pb.z;
        luma_delta += lb - la;
        if (std::max({dx, dy, dz}) > 0.05f) ++changed;
    }
    const double n = static_cast<double>(a.linear.size());
    stats.mean_abs = sum / (3.0 * n);
    stats.changed_fraction = static_cast<float>(changed / n);
    stats.signed_luma_delta = static_cast<float>(luma_delta / n);
    return stats;
}

double high_frequency_difference(const ImageData& a, const ImageData& b) {
    expect(a.display.size() == b.display.size(), "image sizes differ");
    const uint w = a.resolution.x, h = a.resolution.y;
    if (w < 3 || h < 3) return 0.0;
    double sum = 0.0;
    size_t count = 0;
    for (uint y = 1; y + 1 < h; ++y) {
        for (uint x = 1; x + 1 < w; ++x) {
            const auto at = [&](int dx, int dy, int c) {
                const uint i = static_cast<uint>(static_cast<int>(y) + dy) * w +
                               static_cast<uint>(static_cast<int>(x) + dx);
                return a.display[i][c] - b.display[i][c];
            };
            for (int c = 0; c < 3; ++c) {
                const float d = at(0, 0, c);
                const float avg = 0.25f * (at(-1, 0, c) + at(1, 0, c) + at(0, -1, c) + at(0, 1, c));
                sum += std::abs(d - avg);
                ++count;
            }
        }
    }
    return sum / static_cast<double>(std::max<size_t>(count, 1u));
}

void write_ppm(const fs::path& path, const ImageData& image) {
    std::ofstream out(path, std::ios::binary);
    if (!out) throw std::runtime_error("failed to write PPM");
    out << "P6\n" << image.resolution.x << ' ' << image.resolution.y << "\n255\n";
    for (const auto& p : image.display) {
        const auto to_byte = [](float v) -> unsigned char {
            const float c = std::isfinite(v) ? std::clamp(v, 0.f, 1.f) : 0.f;
            return static_cast<unsigned char>(std::lround(c * 255.f));
        };
        const unsigned char rgb[3] = {to_byte(p.x), to_byte(p.y), to_byte(p.z)};
        out.write(reinterpret_cast<const char*>(rgb), 3);
    }
}

double percentile(std::vector<double> values, double p) {
    if (values.empty()) return 0.0;
    std::sort(values.begin(), values.end());
    const double index = p * static_cast<double>(values.size() - 1);
    const size_t lo = static_cast<size_t>(std::floor(index));
    const size_t hi = static_cast<size_t>(std::ceil(index));
    const double t = index - static_cast<double>(lo);
    return values[lo] * (1.0 - t) + values[hi] * t;
}

struct TimingResult {
    std::vector<double> frame_ms;
    std::vector<double> integrator_ms;
    ImageData image;
    ImageStats stats;
    float first_frame_ms{};
    bool software_trace{};
};

TimingResult run_timed(const DataWrap& scene_config, const fs::path& fixture, int warmup, int frames) {
    auto pipeline = create_pipeline(scene_config, fixture);
    TimingResult result;
    result.software_trace = pipeline->device().software_trace();
    auto started = std::chrono::steady_clock::now();
    render_warmup(*pipeline, 1);
    auto first_done = std::chrono::steady_clock::now();
    result.first_frame_ms = static_cast<float>(std::chrono::duration<double, std::milli>(first_done - started).count());
    render_warmup(*pipeline, std::max(0, warmup - 1));
    for (int i = 0; i < frames; ++i) {
        const auto t0 = std::chrono::steady_clock::now();
        pipeline->upload_data();
        pipeline->display(1.0 / 60.0);
        pipeline->stream() << synchronize() << commit();
        const auto t1 = std::chrono::steady_clock::now();
        result.frame_ms.push_back(std::chrono::duration<double, std::milli>(t1 - t0).count());
        result.integrator_ms.push_back(pipeline->cur_render_time());
    }
    download_image(*pipeline, result.image);
    result.stats = image_stats(result.image);
    return result;
}

// ---------------------------------------------------------------------------
// Self-test: feature toggles and edge cases on the real Vulkan device.
// ---------------------------------------------------------------------------
void self_test(const fs::path& fixture) {
    const uint2 res{480, 270};
    const auto base_scene = build_scene(res, "npr", npr_params());

    // Hero render, stability and image-content sanity.
    {
        auto pipeline = create_pipeline(base_scene, fixture);
        render_warmup(*pipeline, 2);
        const auto hero = render_and_download(*pipeline, 4);
        const auto stats = image_stats(hero);
        std::cout << "NPR self-test hero: mean_luma=" << stats.mean_luma
                  << " std=" << stats.std_luma << " saturation=" << stats.mean_saturation
                  << " dark=" << stats.dark_fraction << " tracing="
                  << (pipeline->device().software_trace() ? "software-sdf" : "hardware-raytracing") << '\n';
        expect(stats.valid_pixels == size_t(res.x) * res.y, "NPR output size mismatch");
        expect(stats.mean_luma > 0.05f && stats.mean_luma < 0.95f, "NPR image has invalid luminance");
        expect(stats.std_luma > 0.04f, "NPR image lacks shading contrast");
        expect(stats.mean_saturation > 0.10f, "NPR image lost stylized color");
        // Default ink is intentionally tinted and softened rather than pure
        // black; silhouettes should still produce clearly darker line pixels.
        expect(stats.min_luma < 0.30f || stats.dark_fraction > 0.0005f,
               "NPR image lacks ink/outline pixels");

        // Resolution change must resize all registered NPR ScreenBuffers and
        // discard history without stale pixels or dispatch failures.
        pipeline->change_resolution({320, 180});
        pipeline->upload_data();
        pipeline->display(1.0 / 60.0);
        pipeline->stream() << synchronize() << commit();
        ImageData resized_image;
        download_image(*pipeline, resized_image);
        expect(resized_image.resolution.x == 320 && resized_image.resolution.y == 180, "resize output extent mismatch");
        const auto resized_stats = image_stats(resized_image);
        expect(resized_stats.mean_luma > 0.04f && resized_stats.std_luma > 0.03f, "resized NPR render is invalid");
    }

    // Feature toggles. Each pair is rendered with max_history=1, no grain, so
    // differences come only from the toggled feature on a stationary camera.
    const auto deterministic = [&](DataWrap param) {
        param["max_history"] = 1;
        param["grain"] = 0.0f;
        return param;
    };
    auto render_variant = [&](const std::string& lighting, DataWrap param, int frames = 1) {
        auto config = build_scene(res, "npr", deterministic(std::move(param)), lighting);
        auto pipeline = create_pipeline(config, fixture);
        render_warmup(*pipeline, 1);
        // Engine frame_index now equals 1; render one more frame if requested.
        return frames <= 1 ? render_and_download(*pipeline, 0) : render_and_download(*pipeline, frames - 1);
    };

    // Outline pass changes silhouette pixels and darkens them.
    {
        DataWrap on = npr_params({{"outline", true}, {"gi", false}, {"shadows", false}, {"sky_gradient_mix", 0.7f}});
        DataWrap off = npr_params({{"outline", false}, {"gi", false}, {"shadows", false}, {"sky_gradient_mix", 0.7f}});
        const auto a = render_variant("sun_env", on);
        const auto b = render_variant("sun_env", off);
        const auto diff = diff_stats(b, a);  // b -> a (outline enabled)
        std::cout << "NPR outline toggle: mean_abs=" << diff.mean_abs << " changed=" << diff.changed_fraction
                  << " luma_delta=" << diff.signed_luma_delta << '\n';
        expect(diff.changed_fraction > 0.002f, "outline toggle did not change silhouette pixels");
        expect(diff.signed_luma_delta < -0.0002f, "outline pass must darken silhouette pixels");
    }

    // Inner crease lines belong to hard-surface/fold style, not smooth organic
    // domains: the cube's interior crease edges are inked with a body material
    // but skipped once the same surface is classified as face.
    {
        const auto render_crease_span = [&](const char* material_name) {
            auto config_on = build_scene(res, "npr",
                                         deterministic(npr_params({{"outline", true}, {"gi", false},
                                                                   {"shadows", false}, {"max_history", 1}})));
            auto config_off = config_on;
            config_off["render"]["integrator"]["param"]["outline"] = false;
            for (auto* config : {&config_on, &config_off}) {
                (*config)["scene"]["materials"][3]["name"] = material_name;
                (*config)["scene"]["shapes"][3]["param"]["material"] = material_name;
            }
            auto pipeline_on = create_pipeline(config_on, fixture);
            render_warmup(*pipeline_on, 1);
            const auto outlined = render_and_download(*pipeline_on, 0);
            auto pipeline_off = create_pipeline(config_off, fixture);
            render_warmup(*pipeline_off, 1);
            const auto plain = render_and_download(*pipeline_off, 0);
            return diff_stats(plain, outlined);  // plain -> outlined
        };
        const auto body = render_crease_span("cube");
        const auto face = render_crease_span("skin_face");
        std::cout << "NPR smooth-domain inner crease: body_changed=" << body.changed_fraction
                  << " face_changed=" << face.changed_fraction << '\n';
        expect(body.changed_fraction > face.changed_fraction + 0.0002f,
               "face/skin domains must skip inner crease outlines on smooth surfaces");
        expect(face.signed_luma_delta < -0.00005f, "silhouette outline must remain after skipping inner crease");
    }

    // Shadow ray removes direct light on occluded pixels.
    {
        DataWrap on = npr_params({{"outline", false}, {"gi", false}, {"shadows", true}});
        DataWrap off = npr_params({{"outline", false}, {"gi", false}, {"shadows", false}});
        const auto shadowed = render_variant("sun_env", on);
        const auto unshadowed = render_variant("sun_env", off);
        const auto diff = diff_stats(unshadowed, shadowed);
        std::cout << "NPR shadow toggle: mean_abs=" << diff.mean_abs << " changed=" << diff.changed_fraction
                  << " luma_delta=" << diff.signed_luma_delta << '\n';
        expect(diff.changed_fraction > 0.01f, "shadow toggle did not affect a meaningful pixel area");
        expect(diff.signed_luma_delta < -0.001f, "shadow ray did not darken occluded surfaces");
    }

    // One-bounce GI changes shading (sky visibility + colored bounce light).
    {
        DataWrap on = npr_params({{"outline", false}, {"gi", true}, {"gi_rays", 1}, {"shadows", true}});
        DataWrap off = npr_params({{"outline", false}, {"gi", false}, {"gi_rays", 0}, {"shadows", true}});
        const auto with_gi = render_variant("sun_env", on);
        const auto without_gi = render_variant("sun_env", off);
        const auto diff = diff_stats(without_gi, with_gi);
        std::cout << "NPR GI toggle: mean_abs=" << diff.mean_abs << " changed=" << diff.changed_fraction
                  << " luma_delta=" << diff.signed_luma_delta << '\n';
        expect(diff.mean_abs > 0.003 || diff.changed_fraction > 0.01f, "GI toggle had no visible effect");
    }

    // Spatial GI denoise: the default 5x5 bilateral resolve must strongly
    // suppress high-frequency GI grain even with temporal history disabled.
    {
        DataWrap base = npr_params({{"outline", false}, {"gi", true}, {"gi_rays", 1}, {"shadows", true}});
        DataWrap off_param = base;
        off_param["gi"] = false;
        const auto gi_off = render_variant("sun_env", off_param);
        DataWrap unfiltered_param = base;
        unfiltered_param["gi_filter_radius"] = 0;
        const auto unfiltered = render_variant("sun_env", unfiltered_param);
        DataWrap filtered_param = base;
        filtered_param["gi_filter_radius"] = 2;
        const auto filtered = render_variant("sun_env", filtered_param);
        const double noise_unfiltered = high_frequency_difference(unfiltered, gi_off);
        const double noise_filtered = high_frequency_difference(filtered, gi_off);
        std::cout << "NPR GI spatial filter: unfiltered_hf=" << noise_unfiltered
                  << " filtered_hf=" << noise_filtered << '\n';
        expect(noise_unfiltered > 0.001, "GI grain regression fixture is too clean");
        expect(noise_filtered < noise_unfiltered * 0.7,
               "GI bilateral resolve did not reduce single-sample colored grain");
    }

    // Short-range AO: turns on contact occlusion, shifts cel thresholds and
    // attenuates indirect/ambient without tinting albedo. Compare converged
    // frames with the AO pass disabled.
    {
        DataWrap on_param = npr_params({{"outline", false}, {"gi", false}, {"shadows", false},
                                        {"ao", true}, {"ao_rays", 1}, {"ao_shift", 0.12f},
                                        {"max_history", 16}, {"grain", 0.0f}});
        DataWrap off_param = on_param;
        off_param["ao"] = false;
        const auto ao_on = render_variant("sun_env", on_param, 8);
        const auto ao_off = render_variant("sun_env", off_param, 8);
        const auto diff = diff_stats(ao_off, ao_on);
        std::cout << "NPR AO toggle: mean_abs=" << diff.mean_abs << " changed=" << diff.changed_fraction
                  << " luma_delta=" << diff.signed_luma_delta << '\n';
        expect(diff.changed_fraction > 0.002f, "AO toggle did not affect contact/grazing regions");
        expect(diff.signed_luma_delta < -0.0002f, "AO pass did not darken occluded regions");
    }

    // Directional depth-tested rim light: adding rim changes grazing
    // silhouette/backlight pixels and brightens them when shadows are off.
    {
        DataWrap on = npr_params({{"outline", false}, {"gi", false}, {"shadows", false},
                                  {"rim_strength", 0.9f}, {"max_history", 1}, {"grain", 0.0f}});
        DataWrap off = on;
        off["rim_strength"] = 0.0f;
        const auto rim_on = render_variant("sun_env", on);
        const auto rim_off = render_variant("sun_env", off);
        const auto diff = diff_stats(rim_off, rim_on);
        std::cout << "NPR rim light: mean_abs=" << diff.mean_abs << " changed=" << diff.changed_fraction
                  << " luma_delta=" << diff.signed_luma_delta << '\n';
        expect(diff.changed_fraction > 0.0005f, "rim light toggle did not affect silhouette pixels");
        expect(diff.signed_luma_delta > 0.00005f, "rim light did not brighten lit-side edges");
    }

    // Material-aware specular: rough cloth/skin must look matte while smooth
    // surfaces keep their highlights (otherwise rough materials look oily).
    {
        const auto render_spec = [&](float roughness) {
            DataWrap on_param = npr_params({{"outline", false}, {"gi", false}, {"shadows", true},
                                            {"spec_strength", 0.8f}, {"max_history", 1}, {"grain", 0.0f}});
            DataWrap on_scene = build_scene(res, "npr", on_param, "sun_env");
            on_scene["scene"]["materials"][2]["param"]["roughness"] = roughness;
            auto on_pipeline = create_pipeline(on_scene, fixture);
            render_warmup(*on_pipeline, 1);
            const auto on = render_and_download(*on_pipeline, 0);
            DataWrap off_param = on_param;
            off_param["spec_strength"] = 0.0f;
            DataWrap off_scene = build_scene(res, "npr", off_param, "sun_env");
            off_scene["scene"]["materials"][2]["param"]["roughness"] = roughness;
            auto off_pipeline = create_pipeline(off_scene, fixture);
            render_warmup(*off_pipeline, 1);
            const auto off = render_and_download(*off_pipeline, 0);
            return diff_stats(off, on).mean_abs;
        };
        const double smooth_spec = render_spec(0.15f);
        const double rough_spec = render_spec(0.68f);
        std::cout << "NPR material-aware specular: smooth=" << smooth_spec << " rough=" << rough_spec << '\n';
        expect(smooth_spec > rough_spec * 2.0,
               "rough surfaces must receive far less synthetic specular than smooth ones");
    }

    // Half-resolution shadow/GI tracing with depth-normal-aware upsampling:
    // the default 0.5 scale must stay close to full-resolution tracing (1.0)
    // and exercise the low-resolution guides and fallback path.
    {
        DataWrap half = npr_params({{"outline", false}, {"gi", true}, {"gi_rays", 1},
                                    {"shadows", true}, {"lighting_scale", 0.5f}, {"max_history", 16}});
        DataWrap full = half;
        full["lighting_scale"] = 1.0f;
        const auto half_image = render_variant("sun_env", half, 6);
        const auto full_image = render_variant("sun_env", full, 6);
        const auto diff = diff_stats(full_image, half_image);
        std::cout << "NPR half-res lighting upsample: mean_abs=" << diff.mean_abs
                  << " changed=" << diff.changed_fraction << " luma_delta=" << diff.signed_luma_delta << '\n';
        expect(diff.mean_abs < 0.08f, "half-resolution lighting diverged from full-resolution reference");
        const auto half_stats = image_stats(half_image);
        expect(half_stats.mean_luma > 0.05f && half_stats.std_luma > 0.04f,
               "half-resolution lighting output is invalid");
    }

    // Stationary temporal accumulation: successive-frame deltas shrink.
    {
        auto config = build_scene(res, "npr", npr_params({{"outline", false}, {"gi", true}, {"gi_rays", 1},
                                                          {"shadows", true}, {"grain", 0.0f},
                                                          {"max_history", 12}}));
        auto pipeline = create_pipeline(config, fixture);
        render_warmup(*pipeline, 1);
        ImageData first, second, late_a, late_b;
        download_image(*pipeline, first);
        render_warmup(*pipeline, 1); download_image(*pipeline, second);
        render_warmup(*pipeline, 8); download_image(*pipeline, late_a);
        render_warmup(*pipeline, 1); download_image(*pipeline, late_b);
        const double early = mean_abs_diff(first, second);
        const double late = mean_abs_diff(late_a, late_b);
        std::cout << "NPR temporal accumulation: frame1-2=" << early << " frame10-11=" << late << '\n';
        expect(early > 0.0005, "GI noise is missing; temporal test needs noisy first frames");
        expect(late < early * 0.8, "stationary history did not reduce frame-to-frame GI noise");
    }

    // Moving-camera temporal reprojection: consecutive-frame deltas must shrink
    // when low-res GI history is reprojected through the motion-vector buffer.
    {
        const auto capture_moving = [&](uint max_history, int frames, ImageData& before_last) {
            DataWrap param = npr_params({{"outline", false}, {"gi", true}, {"gi_rays", 1},
                                         {"shadows", true}, {"grain", 0.0f}});
            param["max_history"] = max_history;
            auto config = build_scene(res, "npr", param);
            auto pipeline = create_pipeline(config, fixture);
            render_warmup(*pipeline, 1);
            ImageData current;
            download_image(*pipeline, current);
            for (int i = 0; i < frames; ++i) {
                auto& camera = pipeline->scene().sensor();
                camera->set_position(camera->position() + make_float3(0.004f, 0.f, 0.f));
                camera->update_device_data();
                pipeline->upload_data();
                pipeline->display(1.0 / 60.0);
                if (i + 1 == frames) before_last = current;
                download_image(*pipeline, current);
            }
            return current;
        };
        ImageData no_history_prev, history_prev;
        const auto no_history = capture_moving(1u, 8, no_history_prev);
        const auto with_history = capture_moving(12u, 8, history_prev);
        const double delta_no_history = mean_abs_diff(no_history_prev, no_history);
        const double delta_history = mean_abs_diff(history_prev, with_history);
        const auto denoise_diff = diff_stats(no_history, with_history);
        std::cout << "NPR moving-camera temporal: no_history_delta=" << delta_no_history
                  << " history_delta=" << delta_history
                  << " image_diff=" << denoise_diff.mean_abs << '\n';
        expect(delta_no_history > 0.0005, "moving-camera noise is missing");
        expect(delta_history < delta_no_history * 0.85,
               "motion-vector GI reprojection did not reduce moving-camera noise");
        expect(denoise_diff.mean_abs > 0.0003 && denoise_diff.mean_abs < 0.06,
               "moving-camera GI history either stayed inactive or ghosted");
    }

    // Glossy/metallic surfaces must not receive raw one-sample diffuse GI.
    {
        DataWrap param = npr_params({{"outline", false}, {"shadows", true}, {"grain", 0.0f},
                                     {"max_history", 1}, {"gi_filter_radius", 2}});
        param["gi"] = true;
        param["gi_rays"] = 1;
        auto on_config = build_scene(res, "npr", param, "sun_only", true);
        auto pipeline_on = create_pipeline(on_config, fixture);
        render_warmup(*pipeline_on, 1);
        ImageData metallic_gi_on;
        download_image(*pipeline_on, metallic_gi_on);
        param["gi"] = false;
        auto off_config = build_scene(res, "npr", param, "sun_only", true);
        auto pipeline_off = create_pipeline(off_config, fixture);
        render_warmup(*pipeline_off, 1);
        ImageData metallic_gi_off;
        download_image(*pipeline_off, metallic_gi_off);
        const auto diff = diff_stats(metallic_gi_off, metallic_gi_on);
        std::cout << "NPR metallic GI gate: mean_abs=" << diff.mean_abs
                  << " changed=" << diff.changed_fraction << '\n';
        expect(diff.mean_abs < 0.002f, "metallic surfaces must not receive diffuse GI noise");
    }

    // Environment-only scenes use the virtual key fallback instead of
    // sampling a non-directional light per pixel.
    {
        auto config = build_scene(res, "npr", npr_params({{"outline", true}, {"gi", true}, {"gi_rays", 1}}),
                                  "env_only");
        auto pipeline = create_pipeline(config, fixture);
        render_warmup(*pipeline, 2);
        const auto image = render_and_download(*pipeline, 2);
        const auto stats = image_stats(image);
        std::cout << "NPR env-only fallback: mean_luma=" << stats.mean_luma
                  << " std=" << stats.std_luma << " saturation=" << stats.mean_saturation << '\n';
        expect(stats.mean_luma > 0.05f && stats.std_luma > 0.03f, "environment-only NPR fallback is flat or black");
    }

    // Sun-only scene exercises the environment-miss free path.
    {
        auto config = build_scene(res, "npr", npr_params({{"outline", true}, {"gi", true}, {"gi_rays", 1},
                                                          {"shadows", true}}),
                                  "sun_only");
        auto pipeline = create_pipeline(config, fixture);
        render_warmup(*pipeline, 2);
        const auto image = render_and_download(*pipeline, 2);
        const auto stats = image_stats(image);
        std::cout << "NPR sun-only: mean_luma=" << stats.mean_luma << " std=" << stats.std_luma << '\n';
        expect(stats.mean_luma > 0.04f && stats.std_luma > 0.03f, "sun-only NPR render is invalid");
    }

    // Unlit scenes stay black: no ambient, sky gradient or GI is invented when
    // both sun and environment have zero energy.
    {
        auto config = build_scene(res, "npr", npr_params({{"outline", true}, {"gi", true}, {"gi_rays", 1}}), "none");
        auto pipeline = create_pipeline(config, fixture);
        render_warmup(*pipeline, 2);
        const auto image = render_and_download(*pipeline, 1);
        const auto stats = image_stats(image);
        std::cout << "NPR unlit: mean_luma=" << stats.mean_luma << " max_luma=" << stats.max_luma
                  << " dark=" << stats.dark_fraction << '\n';
        // Ink silhouettes may remain, but no surface, sky or GI energy may be invented.
        expect(stats.mean_luma < 0.015f && stats.std_luma < 0.03f, "unlit NPR scene must contain no invented light");
    }

    std::cout << "PASS: VisionNprTests (plugin, outlines, shadows, GI, temporal history, resize, light fallbacks)\n";
}

// ---------------------------------------------------------------------------
// Benchmark mode.
// ---------------------------------------------------------------------------
struct Scenario {
    std::string name;
    std::string integrator;
    DataWrap param;
    std::string lighting{"sun_env"};
    uint2 resolution{};
};

struct ReportEntry {
    std::string name;
    std::string integrator;
    std::string lighting;
    uint2 resolution{};
    int warmup{};
    int frames{};
    double first_frame_ms{};
    double mean_ms{};
    double median_ms{};
    double p95_ms{};
    double fps{};
    ImageStats stats{};
    std::string image;
};

void write_report(const fs::path& out_dir, const std::vector<ReportEntry>& entries,
                  const fs::path& fixture, int warmup, int frames, bool software_trace, const std::string& backend) {
    std::ofstream out(out_dir / "report.json");
    out << std::setprecision(6);
    out << "{\n";
    out << "  \"renderer\": \"vision-integrator-npr\",\n";
    out << "  \"fixture\": \"" << fixture.generic_string() << "\",\n";
    out << "  \"device_software_trace\": " << (software_trace ? "true" : "false") << ",\n";
    out << "  \"software_backend\": \"" << backend << "\",\n";
    out << "  \"warmup_frames\": " << warmup << ",\n";
    out << "  \"timed_frames\": " << frames << ",\n";
    out << "  \"entries\": [\n";
    for (size_t i = 0; i < entries.size(); ++i) {
        const auto& e = entries[i];
        out << "    {\n";
        out << "      \"name\": \"" << e.name << "\",\n";
        out << "      \"integrator\": \"" << e.integrator << "\",\n";
        out << "      \"lighting\": \"" << e.lighting << "\",\n";
        out << "      \"resolution\": [" << e.resolution.x << ", " << e.resolution.y << "],\n";
        out << "      \"first_frame_ms\": " << e.first_frame_ms << ",\n";
        out << "      \"mean_ms\": " << e.mean_ms << ",\n";
        out << "      \"median_ms\": " << e.median_ms << ",\n";
        out << "      \"p95_ms\": " << e.p95_ms << ",\n";
        out << "      \"fps\": " << e.fps << ",\n";
        out << "      \"mean_luma\": " << e.stats.mean_luma << ",\n";
        out << "      \"std_luma\": " << e.stats.std_luma << ",\n";
        out << "      \"mean_saturation\": " << e.stats.mean_saturation << ",\n";
        out << "      \"dark_fraction\": " << e.stats.dark_fraction << ",\n";
        out << "      \"image\": \"" << e.image << "\"\n";
        out << "    }" << (i + 1 == entries.size() ? "\n" : ",\n");
    }
    out << "  ]\n";
    out << "}\n";
}

std::vector<uint2> parse_resolutions(const std::string& text) {
    std::vector<uint2> result;
    std::stringstream stream(text);
    std::string item;
    while (std::getline(stream, item, ',')) {
        const auto x = item.find('x');
        if (x == std::string::npos) throw std::runtime_error("resolution must be WIDTHxHEIGHT");
        result.push_back({static_cast<uint32_t>(std::stoul(item.substr(0, x))),
                          static_cast<uint32_t>(std::stoul(item.substr(x + 1)))});
    }
    if (result.empty()) result.push_back({1280, 720});
    return result;
}

void benchmark(const fs::path& out_dir, const std::vector<uint2>& resolutions, int frames, bool compare_pt) {
    fs::create_directories(out_dir);
    const TempFixture fixture;
    const int warmup = 4;
    std::vector<ReportEntry> entries;
    bool software_trace = false;

    auto run_entry = [&](const Scenario& scenario) {
        const auto config = build_scene(scenario.resolution, scenario.integrator, scenario.param, scenario.lighting);
        const auto result = run_timed(config, fixture.path, warmup, frames);
        software_trace = result.software_trace;
        const std::string stem = scenario.name + "_" + std::to_string(scenario.resolution.x) + "x" +
                                 std::to_string(scenario.resolution.y);
        const std::string file = stem + ".ppm";
        write_ppm(out_dir / file, result.image);
        ReportEntry entry;
        entry.name = scenario.name;
        entry.integrator = scenario.integrator;
        entry.lighting = scenario.lighting;
        entry.resolution = scenario.resolution;
        entry.warmup = warmup;
        entry.frames = frames;
        entry.first_frame_ms = result.first_frame_ms;
        entry.mean_ms = std::accumulate(result.frame_ms.begin(), result.frame_ms.end(), 0.0) / result.frame_ms.size();
        entry.median_ms = percentile(result.frame_ms, 0.5);
        entry.p95_ms = percentile(result.frame_ms, 0.95);
        entry.fps = 1000.0 / std::max(entry.mean_ms, 1e-6);
        entry.stats = result.stats;
        entry.image = file;
        std::cout << "[bench] " << stem << " mean=" << std::fixed << std::setprecision(2) << entry.mean_ms
                  << "ms median=" << entry.median_ms << "ms p95=" << entry.p95_ms
                  << "ms fps=" << entry.fps << " luma=" << entry.stats.mean_luma << '\n';
        entries.push_back(entry);
    };

    // Stylized passes at user-selected output resolutions.
    for (uint2 res : resolutions) {
        run_entry({"npr_full", "npr",
                   npr_params({{"gi", true}, {"gi_rays", 1}, {"shadows", true}, {"outline", true},
                               {"post", true}, {"max_history", 16}}),
                   "sun_env", res});
        if (res.x <= 1280 || res.y <= 720) {
            run_entry({"npr_no_gi", "npr",
                       npr_params({{"gi", false}, {"gi_rays", 0}, {"shadows", true}, {"outline", true},
                                   {"post", true}, {"max_history", 16}}),
                       "sun_env", res});
            run_entry({"npr_fullres", "npr",
                       npr_params({{"gi", true}, {"gi_rays", 1}, {"shadows", true}, {"outline", true},
                                   {"post", true}, {"max_history", 16}, {"lighting_scale", 1.0f}}),
                       "sun_env", res});
            run_entry({"npr_gi2", "npr",
                       npr_params({{"gi", true}, {"gi_rays", 2}, {"shadows", true}, {"outline", true},
                                   {"post", true}, {"max_history", 16}}),
                       "sun_env", res});
            run_entry({"npr_cheap", "npr",
                       npr_params({{"gi", false}, {"gi_rays", 0}, {"shadows", false}, {"outline", true},
                                   {"post", false}, {"max_history", 1}}),
                       "sun_env", res});
            run_entry({"npr_env_only", "npr",
                       npr_params({{"gi", true}, {"gi_rays", 1}, {"shadows", true}, {"outline", true},
                                   {"post", true}}),
                       "env_only", res});
        }
    }

    // Baseline: unbiased path tracing with the same scene and ray budget
    // (direct + one diffuse bounce, 1 spp, no denoiser, no accumulation).
    if (compare_pt) {
        for (uint2 res : resolutions) {
            if (res.x * res.y > 1280u * 720u) continue;
            DataWrap pt = DataWrap::parse(R"({"max_depth":2,"min_depth":1,"rr_threshold":1.0,
                "denoiser":{"type":"ReBLUR","param":{"enabled":false}}})");
            run_entry({"pt_direct_1bounce", "pt", pt, "sun_env", res});
        }
    }

    const char* backend_env = std::getenv("OC_SOFTWARE_BACKEND");
    const std::string backend = software_trace
                                    ? ((backend_env && *backend_env) ? backend_env : "clipmap")
                                    : "hardware";
    write_report(out_dir, entries, fixture.path, warmup, frames, software_trace, backend);
}

void render_hero(const fs::path& out_dir, uint2 resolution, int frames,
                 const std::vector<std::string>& overrides = {}) {
    fs::create_directories(out_dir);
    const TempFixture fixture;
    DataWrap param = npr_params({{"gi", true}, {"gi_rays", 1}, {"shadows", true},
                                 {"outline", true}, {"post", true}, {"max_history", 16}});
    for (const auto& item : overrides) apply_override(param, item);
    const auto config = build_scene(resolution, "npr", param);
    const auto result = run_timed(config, fixture.path, 6, frames);
    const fs::path file = out_dir / ("npr_hero_" + std::to_string(resolution.x) + "x" +
                                     std::to_string(resolution.y) + ".ppm");
    write_ppm(file, result.image);
    const double mean = std::accumulate(result.frame_ms.begin(), result.frame_ms.end(), 0.0) /
                        static_cast<double>(result.frame_ms.size());
    std::cout << "NPR hero " << resolution.x << 'x' << resolution.y
              << " mean_ms=" << mean << " fps=" << 1000.0 / mean
              << " tracing=" << (result.software_trace ? "software-sdf" : "hardware-raytracing")
              << " mean_luma=" << result.stats.mean_luma << " std=" << result.stats.std_luma
              << " image=" << file.generic_string() << '\n';
}

int parse_int(const char* value, int fallback) {
    if (!value || !*value) return fallback;
    return std::atoi(value);
}

}// namespace

int main(int argc, char** argv) {
    try {
        Device device;
        Global::instance().set_device(&device);
        bool self = false;
        fs::path benchmark_dir;
        fs::path hero_dir;
        std::string res_text = "1280x720,1920x1080";
        int frames = 16;
        bool compare_pt = false;
        std::vector<std::string> overrides;
        for (int i = 1; i < argc; ++i) {
            const std::string_view arg = argv[i];
            if (arg == "--self-test") {
                self = true;
            } else if (arg == "--benchmark" && i + 1 < argc) {
                benchmark_dir = argv[++i];
            } else if (arg == "--hero" && i + 1 < argc) {
                hero_dir = argv[++i];
            } else if (arg == "--res" && i + 1 < argc) {
                res_text = argv[++i];
            } else if (arg == "--frames" && i + 1 < argc) {
                frames = std::max(1, parse_int(argv[++i], 16));
            } else if (arg == "--compare-pt") {
                compare_pt = true;
            } else if (arg == "--param" && i + 1 < argc) {
                overrides.push_back(argv[++i]);
            } else {
                std::cerr << "Unknown argument: " << arg << '\n';
                return 2;
            }
        }
        if (!benchmark_dir.empty()) {
            benchmark(benchmark_dir, parse_resolutions(res_text), frames, compare_pt);
            return 0;
        }
        if (!hero_dir.empty()) {
            render_hero(hero_dir, parse_resolutions(res_text).front(), frames, overrides);
            return 0;
        }
        if (!self) {
            std::cerr << "Usage: test-vision-npr --self-test | --benchmark <dir> | --hero <dir>\n";
            return 2;
        }
        const TempFixture fixture;
        self_test(fixture.path);
        return 0;
    } catch (const std::exception& error) {
        std::cerr << "FAIL: " << error.what() << '\n';
        return 1;
    }
}
