//
// NPR ("npr"): stylized cel shading with weak ray tracing.
//
// Pipeline: shared G-buffer -> full-res guide (normal/depth/domain) ->
// half-res GI + short-range AO with spatial/temporal resolve -> full-res
// composite (full-res cast shadow, AA cel bands, AO thresholding, spec/rim) ->
// ThinOutline-style crease/silhouette mask -> 2x2 coverage-AA ink + post.
// All tracing goes through Vision::Geometry, so hardware RayQuery and
// Horizon's SDF fallback are both supported without code changes.
//
// NOTE: This vision is a work in progress and is not yet ready for prime time.
//

#include "base/integral/integrator.h"
#include "base/mgr/pipeline.h"
#include "base/mgr/scene.h"
#include "base/color/spectrum.h"
#include "base/scattering/material.h"
#include "base/sensor/primary_jitter.h"
#include "math/warp.h"
#include "core/util/switch_profile.h"

#include <algorithm>
#include <array>
#include <cmath>
#include <map>
#include <string>

namespace vision {
using namespace ocarina;

namespace {

[[nodiscard]] inline Float npr_smoothstep(const Float &edge0, const Float &edge1, const Float &x) {
    Float t = clamp((x - edge0) / max(edge1 - edge0, 1e-6f), 0.f, 1.f);
    return t * t * (3.f - 2.f * t);
}

[[nodiscard]] inline Float npr_max3(const Float3 &v) {
    return max(v.x, max(v.y, v.z));
}

[[nodiscard]] inline Float3 npr_mix(const Float &t, const Float3 &a, const Float3 &b) {
    return a + t * (b - a);
}

[[nodiscard]] inline Float npr_fract(const Float &x) {
    return x - floor(x);
}

// PCG-style integer hash producing [0, 1). Used for per-pixel GI rotations and
// paper grain instead of sampler state so shading stays independent of PT RNG.
[[nodiscard]] inline Float npr_rand(const Uint &value) {
    Uint a = (value ^ (value >> 16u)) * 0x7feb352du;
    Uint b = (a ^ (a >> 15u)) * 0x846ca68bu;
    Uint c = b ^ (b >> 16u);
    return cast<float>(c >> 8u) * (1.f / 16777216.f);
}

[[nodiscard]] float clamp_setting(float value, float fallback, float low, float high) noexcept {
    return std::clamp(std::isfinite(value) ? value : fallback, low, high);
}

[[nodiscard]] float3 sanitize_color(float3 value, float3 fallback) noexcept {
    auto finite = [](float x) { return std::isfinite(x) ? x : 0.f; };
    if (!std::isfinite(value.x) || !std::isfinite(value.y) || !std::isfinite(value.z)) return fallback;
    return make_float3(std::clamp(finite(value.x), 0.f, 8.f),
                       std::clamp(finite(value.y), 0.f, 8.f),
                       std::clamp(finite(value.z), 0.f, 8.f));
}

[[nodiscard]] uint2 lighting_resolution_for(uint2 res, float scale) noexcept {
    const auto scaled = [scale](uint value) {
        return std::max(1u, static_cast<uint>(std::lround(static_cast<double>(value) * scale)));
    };
    return make_uint2(scaled(res.x), scaled(res.y));
}

// Per-instance NPR parameter table layout (5 x float4 rows per scene instance).
// Row 0: (domain, flags, shade_bias, outline_width_scale)
// Row 1: (outline_color.rgb, rim_width_scale)
// Row 2: (rim_strength_scale, rim_mask, backlight_scale, rim_shadow_gate)
// Row 3: (ao_receive, ao_shift_scale, spec_scale, ao_deep_scale)
// Row 4: (group_id + 1, 0, 0, 0)
constexpr uint npr_table_stride = 5u;

enum NprDomain : uint {
    NprDomainBody = 0u,
    NprDomainFace = 1u,
    NprDomainEye = 2u,
    NprDomainHair = 3u,
    NprDomainSkin = 4u,
};

enum NprFlags : uint {
    NprFlagReceiveShadow = 1u << 0u,
    NprFlagSkipInnerCrease = 1u << 1u,
    NprFlagOutline = 1u << 2u,
    NprFlagSpecular = 1u << 3u,
    NprFlagRim = 1u << 4u,
};

[[nodiscard]] std::string npr_lower_ascii(std::string text) {
    for (char &c : text) {
        if (c >= 'A' && c <= 'Z') c = static_cast<char>(c - 'A' + 'a');
    }
    return text;
}

[[nodiscard]] bool npr_contains_any(const std::string &text,
                                    std::initializer_list<string_view> needles) {
    for (const auto needle : needles) {
        if (text.find(needle.data()) != std::string::npos) return true;
    }
    return false;
}

[[nodiscard]] std::array<float, 12> npr_transform_key(const float4x4 &m) noexcept {
    std::array<float, 12> key{};
    size_t k = 0;
    for (uint col = 0; col < 4 && k < key.size(); ++col) {
        key[k++] = m[col].x;
        key[k++] = m[col].y;
        key[k++] = m[col].z;
    }
    return key;
}

}  // namespace

class NprIntegrator final : public Integrator {
private:
    // Tracing quality / feature switches.
    int gi_rays_{1};
    bool gi_enabled_{true};
    bool shadows_enabled_{true};
    bool outline_enabled_{true};
    bool post_enabled_{true};
    bool taa_enabled_{true};
    uint max_history_{16};
    // Half-resolution shadow/GI tracing scale. Upsampling is always performed
    // in the full-resolution composite from the half-resolution guides.
    float lighting_scale_{0.5f};
    // GI denoise controls: spatial bilateral radius in low-res pixels (0 off,
    // 1 = 3x3, 2 = 5x5) plus an upper bound that removes colored fireflies.
    int gi_filter_radius_{2};
    float gi_clamp_{1.0f};
    // Short-range half-resolution AO traced next to GI. AO only shifts cel
    // thresholds and attenuates indirect/ambient (never albedo directly).
    bool ao_enabled_{true};
    int ao_rays_{2};
    float ao_strength_{1.0f};
    float ao_distance_{0.35f};
    float ao_shift_{0.10f};

    // Stylization palette and controls (all captured at compile time).
    float gi_strength_{0.45f};
    float ambient_strength_{0.045f};
    float albedo_saturation_{1.18f};
    float shadow_threshold_{0.06f};
    float lit_threshold_{0.50f};
    float band_softness_{0.035f};
    float band_aa_scale_{1.0f};
    float shade_bias_{0.0f};
    float key_white_mix_{0.22f};
    float3 shadow_tint_{make_float3(0.34f, 0.39f, 0.68f)};
    float3 half_tint_{make_float3(0.72f, 0.75f, 0.92f)};
    float3 ambient_tint_{make_float3(0.45f, 0.52f, 0.82f)};
    float3 rim_tint_{make_float3(1.0f, 0.95f, 0.85f)};
    float rim_strength_{0.30f};
    float rim_max_width_{4.0f};
    float rim_threshold_{0.02f};
    float rim_fade_{0.10f};
    float rim_fresnel_inner_{0.58f};
    float rim_fresnel_outer_{0.74f};
    float rim_backlight_{0.25f};
    float spec_strength_{0.55f};
    float spec_power_{32.f};
    float spec_threshold_{0.45f};
    float3 virtual_key_direction_{make_float3(0.45f, 0.82f, 0.35f)};

    // Screen-space ink (ThinOutline style crease/silhouette measures, 2x2
    // coverage AA and gamma-corrected alpha). Width is in pixels at 1080p.
    float outline_width_{1.0f};
    float outline_strength_{0.82f};
    float outline_normal_threshold_{0.30f};
    float outline_depth_threshold_{0.01f};
    float3 ink_color_{make_float3(0.014f, 0.011f, 0.026f)};

    // Stylized sky and post.
    float sky_exposure_{0.70f};
    float sky_strength_{1.0f};
    float sky_gradient_mix_{0.82f};
    float sun_glow_{0.8f};
    float3 sky_top_{make_float3(0.14f, 0.32f, 0.74f)};
    float3 sky_horizon_{make_float3(0.92f, 0.58f, 0.42f)};
    float3 sky_ground_{make_float3(0.10f, 0.12f, 0.20f)};

    // Small finishing touches.
    float vignette_{0.16f};
    float grain_{0.012f};
    float fog_density_{0.f};
    float emission_strength_{1.0f};
    float emission_exposure_{1.0f};

    // Compile-time scene light selection.
    uint key_light_index_{InvalidUI32};
    bool has_directional_key_{false};
    bool has_env_light_{false};

    // Full-resolution buffers.
    SP<ScreenBuffer> guide_{make_shared<ScreenBuffer>("NPR guide")};
    SP<ScreenBuffer> ids_{make_shared<ScreenBuffer>("NPR ids")};
    SP<ScreenBuffer> surface_{make_shared<ScreenBuffer>("NPR surface")};
    // Ping-pong final-color history. Slot 0 also carries the legacy stationary
    // accumulation when TAA is disabled.
    std::array<SP<ScreenBuffer>, 2> history_{
        make_shared<ScreenBuffer>("NPR history 0"),
        make_shared<ScreenBuffer>("NPR history 1")};
    SP<ScreenBuffer> outline_mask_{make_shared<ScreenBuffer>("NPR outline mask")};
    // Half-resolution lighting buffers (not registered as full-frame screen
    // buffers; resized explicitly by this integrator).
    SP<ScreenBuffer> lighting_{make_shared<ScreenBuffer>("NPR lighting half")};
    SP<ScreenBuffer> lighting_guide_{make_shared<ScreenBuffer>("NPR lighting guide half")};
    SP<ScreenBuffer> lighting_ids_{make_shared<ScreenBuffer>("NPR lighting ids half")};
    // Ping-pong temporally accumulated low-resolution GI + guide history.
    std::array<SP<ScreenBuffer>, 2> lighting_resolved_{
        make_shared<ScreenBuffer>("NPR lighting resolved 0"),
        make_shared<ScreenBuffer>("NPR lighting resolved 1")};
    std::array<SP<ScreenBuffer>, 2> lighting_guide_history_{
        make_shared<ScreenBuffer>("NPR lighting guide history 0"),
        make_shared<ScreenBuffer>("NPR lighting guide history 1")};
    std::array<SP<ScreenBuffer>, 2> lighting_ids_history_{
        make_shared<ScreenBuffer>("NPR lighting ids history 0"),
        make_shared<ScreenBuffer>("NPR lighting ids history 1")};
    uint2 lighting_res_{};
    mutable uint lighting_parity_{0};

    // Average base color per scene instance, sampled on GI hits instead of
    // rebuilding a full principled material evaluator for every bounce.
    GpuBuffer<float4> instance_albedo_;
    uint instance_albedo_size_{1};
    // Per-instance stylization table (domain/flags/tints/rim/ao/outline).
    GpuBuffer<float4> instance_npr_;
    uint instance_npr_count_{1};

    Shader<void(GBufferParam)> guide_shader_;
    Shader<void(GBufferParam, uint2, uint2)> lighting_shader_;
    Shader<void(GBufferParam, uint2, uint2, Buffer<float4>, Buffer<float4>, Buffer<float4>,
                Buffer<float4>, Buffer<float4>, Buffer<float4>, float)> lighting_resolve_shader_;
    Shader<void(GBufferParam, float, uint2, uint2, Buffer<float4>)> composite_shader_;
    Shader<void(GBufferParam, uint2)> outline_mask_shader_;
    Shader<void(GBufferParam, uint, uint2, Buffer<float4>, Buffer<float4>, float)> outline_shader_;

    struct History {
        uint frame{InvalidUI32};
        uint length{};
        uint64_t visibility_revision{};
        uint64_t projection_revision{};
        float fov{};
        float4x4 camera{};
    };
    mutable History history_state_{};

    struct LightingHistory {
        uint frame{InvalidUI32};
        uint length{1};
        uint64_t projection_revision{};
        float fov{};
        uint2 full_res{};
        uint2 low_res{};
    };
    mutable LightingHistory lighting_history_{};

    struct TaaHistory {
        uint frame{InvalidUI32};
        uint length{1};
        uint64_t projection_revision{};
        float fov{};
        uint2 res{};
        uint parity{0};
    };
    mutable TaaHistory taa_history_{};

    [[nodiscard]] bool taa_active() const noexcept {
        return taa_enabled_ && max_history_ > 1u;
    }

    void update_instance_albedo_table() noexcept {
        const auto &instances = scene().instances();
        vector<float4> table;
        table.reserve(std::max<size_t>(instances.size(), 1u));
        for (const auto &instance : instances) {
            float3 color = make_float3(0.6f);
            if (instance && instance->has_material()) {
                if (const auto *slot = instance->material()->input_slot("color")) {
                    const auto average = slot->average();
                    if (average.size() >= 3u) {
                        auto sanitize = [](float v) { return std::isfinite(v) ? std::clamp(v, 0.f, 1.f) : 0.6f; };
                        color = make_float3(sanitize(average[0]), sanitize(average[1]), sanitize(average[2]));
                    }
                }
            }
            table.push_back(make_float4(color, 1.f));
        }
        if (table.empty()) table.push_back(make_float4(0.6f, 0.6f, 0.6f, 1.f));
        instance_albedo_size_ = static_cast<uint>(table.size());
        instance_albedo_ = device().create_buffer<float4>(table.size(), "NPR instance albedo");
        instance_albedo_.upload_immediately(table.data());
    }

    void update_instance_npr_table() noexcept {
        const auto &instances = scene().instances();
        vector<float4> table;
        table.reserve(std::max<size_t>(instances.size(), 1u) * npr_table_stride);
        std::map<std::array<float, 12>, uint> groups;
        uint next_group = 0u;
        for (const auto &instance : instances) {
            std::string label;
            const Material *material = nullptr;
            if (instance) {
                label = instance->name();
                if (instance->has_material()) material = instance->material().get();
            }
            if (material) {
                label += ' ';
                label += material->name();
            }
            label = npr_lower_ascii(std::move(label));
            // TODO: This should be full configurable per instance in future.
            const bool eye_like = npr_contains_any(label, {"eyeball", "iris", "pupil", "eye", "眼"}) &&
                                  !npr_contains_any(label, {"eyebrow", "eyelash", "eyelid", "眉"});
            const bool face_like = npr_contains_any(label, {"face", "head", "mouth", "lip", "顔", "脸", "頭", "头", "口", "嘴"});
            const bool hair_like = npr_contains_any(label, {"hair", "brow", "lash", "ahoge", "bangs", "fringe", "髪", "发", "髮"});
            const bool skin_like = npr_contains_any(label, {"skin", "body", "肌", "皮"});
            NprDomain domain = NprDomainBody;
            if (eye_like) {
                domain = NprDomainEye;
            } else if (face_like) {
                domain = NprDomainFace;
            } else if (hair_like) {
                domain = NprDomainHair;
            } else if (skin_like) {
                domain = NprDomainSkin;
            }

            uint flags = NprFlagReceiveShadow | NprFlagOutline | NprFlagSpecular | NprFlagRim;
            float shade_bias = shade_bias_;
            float outline_width_scale = 1.f;
            float rim_width_scale = 1.f;
            float rim_strength_scale = 1.f;
            float rim_mask = 1.f;
            float backlight_scale = 1.f;
            float rim_shadow_gate = 1.f;
            float ao_receive = 1.f;
            float ao_shift_scale = 1.f;
            float spec_scale = 1.f;
            float ao_deep_scale = 1.f;
            switch (domain) {
                case NprDomainFace:
                    flags &= ~NprFlagReceiveShadow;
                    flags |= NprFlagSkipInnerCrease;
                    shade_bias += 0.05f;
                    outline_width_scale = 0.8f;
                    rim_width_scale = 0.8f;
                    rim_strength_scale = 0.45f;
                    rim_mask = 0.5f;
                    backlight_scale = 0.5f;
                    ao_receive = 0.35f;
                    ao_shift_scale = 0.25f;
                    ao_deep_scale = 0.25f;
                    spec_scale = 0.6f;
                    break;
                case NprDomainEye:
                    flags &= ~(NprFlagReceiveShadow | NprFlagSpecular | NprFlagRim);
                    flags |= NprFlagSkipInnerCrease;
                    outline_width_scale = 0.55f;
                    rim_width_scale = 0.f;
                    rim_strength_scale = 0.f;
                    rim_mask = 0.f;
                    backlight_scale = 0.f;
                    ao_receive = 0.f;
                    ao_shift_scale = 0.f;
                    ao_deep_scale = 0.f;
                    spec_scale = 0.15f;
                    break;
                case NprDomainHair:
                    rim_width_scale = 1.1f;
                    rim_strength_scale = 0.9f;
                    backlight_scale = 1.2f;
                    ao_receive = 0.9f;
                    break;
                case NprDomainSkin:
                    flags |= NprFlagSkipInnerCrease;
                    shade_bias += 0.02f;
                    rim_strength_scale = 0.8f;
                    rim_mask = 0.85f;
                    backlight_scale = 0.8f;
                    ao_receive = 0.65f;
                    ao_shift_scale = 0.55f;
                    ao_deep_scale = 0.5f;
                    break;
                default:
                    break;
            }

            uint group_id = 0u;
            if (instance) {
                const auto key = npr_transform_key(instance->o2w());
                auto iter = groups.find(key);
                if (iter == groups.end()) {
                    iter = groups.emplace(key, next_group++).first;
                }
                group_id = iter->second;
            }

            table.push_back(make_float4(static_cast<float>(domain), static_cast<float>(flags), shade_bias, outline_width_scale));
            table.push_back(make_float4(ink_color_.x, ink_color_.y, ink_color_.z, rim_width_scale));
            table.push_back(make_float4(rim_strength_scale, rim_mask, backlight_scale, rim_shadow_gate));
            table.push_back(make_float4(ao_receive, ao_shift_scale, spec_scale, ao_deep_scale));
            table.push_back(make_float4(cast<float>(group_id + 1u), 0.f, 0.f, 0.f));
        }
        if (table.empty()) {
            const uint flags = NprFlagReceiveShadow | NprFlagOutline | NprFlagSpecular | NprFlagRim;
            table.push_back(make_float4(static_cast<float>(NprDomainBody), static_cast<float>(flags), shade_bias_, 1.f));
            table.push_back(make_float4(ink_color_.x, ink_color_.y, ink_color_.z, 1.f));
            table.push_back(make_float4(1.f, 1.f, 1.f, 1.f));
            table.push_back(make_float4(1.f, 1.f, 1.f, 1.f));
            table.push_back(make_float4(1.f, 0.f, 0.f, 0.f));
        }
        instance_npr_count_ = static_cast<uint>(table.size() / npr_table_stride);
        instance_npr_ = device().create_buffer<float4>(table.size(), "NPR instance params");
        instance_npr_.upload_immediately(table.data());
    }

    void register_screen_buffers() noexcept {
        auto ensure = [&](const SP<ScreenBuffer> &buffer) {
            if (!buffer->has_registered()) frame_buffer().prepare_screen_buffer(buffer);
        };
        ensure(guide_);
        ensure(ids_);
        ensure(surface_);
        for (auto &buffer : history_) ensure(buffer);
        ensure(outline_mask_);
    }

    void ensure_lighting_buffers() noexcept {
        const uint2 full_res = frame_buffer().resolution();
        const uint2 low_res = lighting_resolution_for(full_res, lighting_scale_);
        const size_t low_pixels = size_t(low_res.x) * low_res.y;
        if (all(low_res == lighting_res_) && lighting_->device_buffer().size() == low_pixels) return;
        lighting_res_ = low_res;
        auto resize = [&](const SP<ScreenBuffer> &buffer) {
            buffer->reset_all(device(), low_pixels, buffer->name());
            buffer->set_bindless_array(frame_buffer().bindless_array());
            buffer->register_self();
        };
        resize(lighting_);
        resize(lighting_guide_);
        resize(lighting_ids_);
        for (auto &buffer : lighting_resolved_) resize(buffer);
        for (auto &buffer : lighting_guide_history_) resize(buffer);
        for (auto &buffer : lighting_ids_history_) resize(buffer);
        history_state_ = {};
        lighting_history_ = {};
        taa_history_ = {};
        lighting_parity_ = 0;
    }

    // Blend with history only while view, projection, geometry and time are
    // contiguous. Unlike motion-vector reprojection this never samples a
    // neighbor pixel, so a single read/write ScreenBuffer is race-free.
    [[nodiscard]] float update_history_weight() const noexcept {
        const auto &camera = scene().sensor();
        const auto transform = camera->host_c2w();
        const auto revision = scene().geometry().gpu_resource()->visibility_revision();
        bool stationary = frame_index_ != 0u && history_state_.frame + 1u == frame_index_ &&
                          history_state_.visibility_revision == revision &&
                          history_state_.projection_revision == camera->external_projection_revision() &&
                          history_state_.fov == camera->fov_y();
        for (uint i = 0; i < 4 && stationary; ++i) stationary = all(transform[i] == history_state_.camera[i]);
        const uint length = stationary ? std::min(history_state_.length + 1u, max_history_) : 1u;
        history_state_ = {frame_index_, length, revision, camera->external_projection_revision(), camera->fov_y(), transform};
        return length > 1u ? 1.f / static_cast<float>(length) : 0.f;
    }

    // Full-resolution G-buffer guides: shading normal, linear view depth and
    // logical instance/domain metadata consumed by band AA, the translucent-
    // style depth-tested rim, and the silhouette/crease outline passes.
    void compile_guide() noexcept {
        Kernel kernel = [&](Var<GBufferParam> param) {
            Env::instance().clear_global_vars();
            const Uint index = dispatch_id();
            load_data();
            RayDataVar ray_data = frame_buffer().rays().read(index);
            RayVar ray = ray_data->to_ray();
            TriangleHitVar hit = param.visibility_buffer.read(index);
            $if(!hit->is_hit()) {
                guide_->write(index, make_float4(0.f));
                ids_->write(index, make_float4(0.f));
                $return();
            };
            Interaction it = pipeline()->geometry().compute_surface_interaction(hit, ray);
            Float3 N = normalize(it.shading.normal());
            N = select(dot(N, it.wo) < 0.f, -N, N);
            const Float depth = dot(it.pos - ray->origin(), ray->direction());
            guide_->write(index, make_float4(N, depth));
            const Uint inst = min(hit.inst_id, instance_npr_count_ - 1u);
            const Uint base = inst * npr_table_stride;
            const Float4 row0 = instance_npr_.read(base);
            const Float4 row4 = instance_npr_.read(base + 4u);
            ids_->write(index, make_float4(1.f, row4.x, row0.x, cast<float>(hit.inst_id)));
        };
        guide_shader_ = device().compile(kernel, "NPR guide");
        guide_shader_.prewarm_compute();
    }

    // Half-resolution GI + short-range AO tracing. Shadows are intentionally
    // traced at full resolution in the composite pass so cel boundaries and
    // cast-shadow silhouettes never inherit half-resolution block seams.
    void compile_lighting() noexcept {
        TLightSampler &light_sampler = renderer().light_sampler();
        const bool has_directional_key = has_directional_key_;
        const uint key_light_index = key_light_index_;
        const bool has_env_light = has_env_light_;
        const int gi_rays = gi_enabled_ ? gi_rays_ : 0;
        const int ao_rays = ao_enabled_ ? ao_rays_ : 0;
        const float ao_distance = ao_distance_;
        const float ao_strength = ao_strength_;
        const float gi_strength = gi_strength_;
        const float gi_clamp = gi_clamp_;
        const float albedo_saturation = albedo_saturation_;
        const float shadow_threshold = shadow_threshold_;
        const float lit_threshold = lit_threshold_;
        const float key_white_mix = key_white_mix_;
        const float3 virtual_key_direction = virtual_key_direction_;
        const float sky_exposure = sky_exposure_;
        const float sky_strength = sky_strength_;
        const float sky_gradient_mix = sky_gradient_mix_;
        const float3 sky_top = sky_top_;
        const float3 sky_horizon = sky_horizon_;
        const float3 sky_ground = sky_ground_;
        const float emission_strength = emission_strength_;
        const float emission_exposure = emission_exposure_;

        Kernel kernel = [&](Var<GBufferParam> param, Uint2 full_res, Uint2 low_res) {
            Env::instance().clear_global_vars();
            const Uint2 low_pixel = dispatch_idx().xy();
            const Uint low_index = dispatch_id();
            TSampler &sampler = renderer().sampler();
            TSensor &camera = scene().sensor();
            sampler->load_data();
            camera->load_data();
            sampler->set_seed(low_pixel, param.frame_index, Dimension::PathTracing);
            RenderEnv render_env;
            render_env.initial(sampler, param.frame_index, spectrum());
            const SampledWavelengths &swl = render_env.sampled_wavelengths();
            load_data();

            const Float scale_x = cast<float>(full_res.x) / cast<float>(low_res.x);
            const Float scale_y = cast<float>(full_res.y) / cast<float>(low_res.y);
            // Alternate the diagonal within each low-res footprint across
            // frames (+0.25*scale / +0.75*scale instead of always the
            // 2x+1 sample), so history covers all four full-res subpixels.
            const Float footprint_phase = select((param.frame_index & 1u) == 0u, 0.25f, 0.75f);
            const Uint2 full_pixel = make_uint2(
                min(cast<uint>(floor((cast<float>(low_pixel.x) + footprint_phase) * scale_x)), full_res.x - 1u),
                min(cast<uint>(floor((cast<float>(low_pixel.y) + footprint_phase) * scale_y)), full_res.y - 1u));
            const Uint full_index = full_pixel.y * full_res.x + full_pixel.x;
            RayDataVar ray_data = frame_buffer().rays().read(full_index);
            RayVar ray = ray_data->to_ray();
            TriangleHitVar hit = param.visibility_buffer.read(full_index);
            const Float3 origin = ray->origin();

            Bool is_hit = hit->is_hit();
            $if(!is_hit) {
                lighting_->write(low_index, make_float4(0.f, 0.f, 0.f, 1.f));
                lighting_guide_->write(low_index, make_float4(0.f));
                lighting_ids_->write(low_index, make_float4(0.f));
                $return();
            };

            Float3 sun_dir = virtual_key_direction;
            Float3 sun_rgb = make_float3(0.f);
            if (has_directional_key) {
                LightSampleContext key_ref;
                key_ref.pos = origin;
                key_ref.ng = make_float3(0.f, 1.f, 0.f);
                key_ref.ns = key_ref.ng;
                LightSample key_sample = light_sampler->sample_wi(
                    SampledLight{key_light_index, 1.f}, key_ref, make_float2(0.5f), swl);
                sun_dir = normalize(key_sample.p_light - key_ref.pos);
                sun_rgb = max(spectrum()->linear_srgb(key_sample.eval.L, swl), make_float3(0.f));
            }
            auto eval_env = [&](const Float3 &dir) {
                Float3 env = make_float3(0.f);
                if (has_env_light) {
                    LightSampleContext ref;
                    ref.pos = origin;
                    ref.ng = dir;
                    ref.ns = dir;
                    LightEval ev = light_sampler->evaluate_miss_wi(ref, dir, swl, LightEvalMode::L);
                    env = max(spectrum()->linear_srgb(ev.L, swl), make_float3(0.f));
                }
                return env;
            };
            // Spherical average probe of the actual environment light. Using
            // live sampler evaluations keeps the stylized ambient/background
            // in sync with sky color/intensity edits without a shader rebuild.
            Float3 env_avg = make_float3(0.f);
            if (has_env_light) {
                env_avg = (eval_env(make_float3(1.f, 0.f, 0.f)) +
                           eval_env(make_float3(-1.f, 0.f, 0.f)) +
                           eval_env(make_float3(0.f, 1.f, 0.f)) +
                           eval_env(make_float3(0.f, -1.f, 0.f)) +
                           eval_env(make_float3(0.f, 0.f, 1.f)) +
                           eval_env(make_float3(0.f, 0.f, -1.f))) * (1.f / 6.f);
            }
            const Float sun_max = npr_max3(sun_rgb);
            const Float sun_on = select(sun_max > 1e-5f, 1.f, 0.f);
            const Float3 sun_hue = sun_rgb / max(sun_max, 1e-5f);
            const Float3 sun_tint = npr_mix(key_white_mix, sun_hue, make_float3(1.f));
            const Float sun_energy = (1.f - exp(-sun_max)) * sun_on;
            const Float env_max = npr_max3(env_avg);
            const Float env_on = select(env_max > 1e-5f, 1.f, 0.f);
            const Float3 env_hue = env_avg / max(env_max, 1e-5f);
            const Float env_energy = (1.f - exp(-env_max)) * env_on;
            const Float3 env_tint = npr_mix(key_white_mix, env_hue, make_float3(1.f));
            const Float3 env_light = env_hue * env_energy;
            // A directional sun drives the cel bands when it has energy. A
            // zero-energy sun falls back to the environment light along the
            // virtual key direction, preserving the env-only stylized look.
            const Bool use_sun_key = sun_on > 0.5f;
            const Float3 key_dir = select(use_sun_key, sun_dir, virtual_key_direction);
            const Float3 key_tint = select(use_sun_key, sun_tint, env_tint);
            const Float key_energy = select(use_sun_key, sun_energy, env_energy);

            // Elevation-compensated stylized key direction: normalize the sun's
            // horizontal component while keeping its vertical component, so a
            // higher sun lights top surfaces more without dropping vertical
            // character/prop surfaces down the cel ramp. Real key_dir is still
            // used for cast shadows and specular highlights.
            auto stylize_key_direction = [&](const Float3 &dir) {
                const Float3 up = make_float3(0.f, 1.f, 0.f);
                const Float3 horizontal = dir - up * dir.y;
                const Float horizontal_len = length(horizontal);
                return select(horizontal_len > 1e-4f,
                              horizontal / max(horizontal_len, 1e-4f) + up * dir.y,
                              dir);
            };
            const Float3 shade_dir = select(use_sun_key, stylize_key_direction(key_dir), key_dir);

            auto sky_radiance = [&](const Float3 &dir) {
                const Float3 env = eval_env(dir);
                const Float3 env_display = make_float3(1.f) - exp(-env * sky_exposure);
                const Float up = npr_smoothstep(0.0f, 0.24f, dir.y);
                Float3 gradient = npr_mix(up, sky_horizon, sky_top);
                const Float below = npr_smoothstep(0.0f, 0.25f, -dir.y);
                gradient = npr_mix(below, gradient, sky_ground);
                // The stylized gradient is tinted and scaled by the live
                // environment radiance instead of emitting a fixed palette
                // over black skies or ignoring environment color changes.
                Float3 sky = npr_mix(sky_gradient_mix, env_display, gradient * env_light) * sky_strength;
                // The sharp sun halo/disc is only for the primary background.
                // At one GI sample per low-res pixel it becomes rare colored
                // fireflies on smooth surfaces, so indirect miss radiance uses
                // the smooth environment/sky response only.
                return sky;
            };
            auto stylize_albedo = [&](const Float3 &source) {
                const Float3 clamped = min(max(source, make_float3(0.02f)), make_float3(1.f));
                const Float luma = dot(clamped, make_float3(0.2126f, 0.7152f, 0.0722f));
                return min(max(luma + (clamped - luma) * albedo_saturation, make_float3(0.f)),
                           make_float3(1.f));
            };

            Interaction it = pipeline()->geometry().compute_surface_interaction(hit, ray);
            Float3 N = normalize(it.shading.normal());
            N = select(dot(N, it.wo) < 0.f, -N, N);

            Float3 indirect = make_float3(0.f);
            if (gi_rays > 0 && gi_strength > 0.f) {
                const Bool near_pole = abs(N.y) > 0.99f;
                const Float3 T_pole = normalize(cross(make_float3(1.f, 0.f, 0.f), N));
                const Float3 T_up = normalize(cross(make_float3(0.f, 1.f, 0.f), N));
                const Float3 T = select(near_pole, T_pole, T_up);
                const Float3 B = cross(N, T);
                const Uint seed = low_index * 747796405u + param.frame_index * 2891336453u + 1u;
                const Float ox = npr_rand(seed);
                const Float oy = npr_rand(seed * 1664525u + 1013904223u);
                for (int sample_index = 0; sample_index < gi_rays; ++sample_index) {
                    const Float t = cast<float>(sample_index) + npr_rand(seed + static_cast<uint>(sample_index) * 31u);
                    const Float ux = npr_fract(0.7548776662f * t + ox);
                    const Float uy = npr_fract(0.5698402909f * t + oy);
                    const Float2 u = min(make_float2(ux, uy), make_float2(0.9995f));
                    const Float3 local = square_to_cosine_hemisphere(u);
                    const Float3 wi = normalize(T * local.x + B * local.y + N * local.z);
                    RayVar gi_ray = it.spawn_ray(wi);
                    TriangleHitVar gi_hit = pipeline()->geometry().trace_closest(gi_ray);
                    Float3 radiance = make_float3(0.f);
                    $if(gi_hit->is_hit()) {
                        Interaction git = pipeline()->geometry().compute_surface_interaction(gi_hit, gi_ray);
                        Float3 gN = normalize(git.shading.normal());
                        gN = select(dot(gN, git.wo) < 0.f, -gN, gN);
                        const Uint albedo_index = min(gi_hit.inst_id, instance_albedo_size_ - 1u);
                        const Float3 gAlb = stylize_albedo(instance_albedo_.read(albedo_index).xyz());
                        const Float gndl = saturate(dot(gN, shade_dir));
                        const Float gband = npr_smoothstep(shadow_threshold, lit_threshold, gndl);
                        const Float3 gLight = key_tint * key_energy * (0.18f + 0.82f * gband) +
                                              env_avg * env_on;
                        radiance = gAlb * gLight;
                        $if(git.has_emission()) {
                            LightSampleContext geref;
                            geref.pos = gi_ray->origin();
                            geref.ng = normalize(-wi);
                            geref.ns = geref.ng;
                            LightEval gee = light_sampler->evaluate_hit_wi(geref, git, swl, LightEvalMode::L);
                            Float3 ger = max(spectrum()->linear_srgb(gee.L, swl), make_float3(0.f)) *
                                         (emission_strength * 2.f);
                            radiance += make_float3(1.f) - exp(-ger * emission_exposure);
                        };
                    } $else {
                        radiance = min(sky_radiance(gi_ray->direction()), make_float3(1.5f));
                    };
                    radiance = clamp(radiance, make_float3(0.f), make_float3(gi_clamp));
                    indirect += radiance;
                }
                indirect = indirect * (1.f / static_cast<float>(gi_rays));
            }

            // Short-range cosine-sampled ambient occlusion. Seeds are
            // independent of the GI toggle so AO stays stable across feature
            // comparisons and accumulates through the shared resolve pass.
            Float ao = 1.f;
            if (ao_rays > 0 && ao_distance > 0.f && ao_strength > 0.f) {
                const Uint inst = min(hit.inst_id, instance_npr_count_ - 1u);
                const Float ao_receive = instance_npr_.read(inst * npr_table_stride + 3u).x;
                $if(ao_receive > 0.01f) {
                    const Bool near_pole = abs(N.y) > 0.99f;
                    const Float3 T_pole = normalize(cross(make_float3(1.f, 0.f, 0.f), N));
                    const Float3 T_up = normalize(cross(make_float3(0.f, 1.f, 0.f), N));
                    const Float3 T = select(near_pole, T_pole, T_up);
                    const Float3 B = cross(N, T);
                    const Uint ao_seed = low_index * 2654435761u + param.frame_index * 40503u + 977u;
                    Float occluded_sum = 0.f;
                    for (int sample_index = 0; sample_index < ao_rays; ++sample_index) {
                        const Uint base_seed = ao_seed + static_cast<uint>(sample_index) * 541u;
                        const Float r1 = npr_rand(base_seed + 1u);
                        const Float r2 = npr_rand(base_seed + 17u);
                        const Float r3 = npr_rand(base_seed + 83u);
                        const Float3 local = square_to_cosine_hemisphere(make_float2(r1, r2));
                        const Float3 wi = normalize(T * local.x + B * local.y + N * local.z);
                        const Float max_d = max(ao_distance * sqrt(max(r3, 0.01f)), 1e-3f);
                        RayVar ao_ray = it.spawn_ray(wi, max_d);
                        const Bool hit_occ = pipeline()->geometry().trace_occlusion(ao_ray);
                        occluded_sum += select(hit_occ, 1.f, 0.f);
                    }
                    ao = 1.f - saturate(occluded_sum / static_cast<float>(ao_rays)) * ao_strength;
                };
            }

            lighting_->write(low_index, make_float4(indirect, ao));
            const Float view_depth = dot(it.pos - origin, ray->direction());
            lighting_guide_->write(low_index, make_float4(N, view_depth));
            const Uint inst = min(hit.inst_id, instance_npr_count_ - 1u);
            const Uint base = inst * npr_table_stride;
            const Float4 row0 = instance_npr_.read(base);
            const Float4 row4 = instance_npr_.read(base + 4u);
            lighting_ids_->write(low_index, make_float4(1.f, row4.x, row0.x, cast<float>(hit.inst_id + 1u)));
        };

        lighting_shader_ = device().compile(kernel, "NPR lighting half");
        lighting_shader_.prewarm_compute();
    }

    // Half-resolution GI/AO resolve: edge-aware spatial filter followed by
    // motion-vector reprojected temporal accumulation. Instance-ID equality is
    // deliberately not a hard gate (split meshes/parts share lighting); edges
    // are guided by normal and relative depth instead, with a relaxed history
    // acceptance threshold.
    void compile_lighting_resolve() noexcept {
        const int filter_radius = std::clamp(gi_filter_radius_, 0, 2);
        const float gi_clamp = gi_clamp_;

        Kernel kernel = [&](Var<GBufferParam> param, Uint2 full_res, Uint2 low_res,
                            BufferVar<float4> resolved_cur, BufferVar<float4> resolved_prev,
                            BufferVar<float4> guide_cur, BufferVar<float4> guide_prev,
                            BufferVar<float4> ids_cur, BufferVar<float4> ids_prev,
                            Float history_blend) {
            Env::instance().clear_global_vars();
            const Uint2 low_pixel = dispatch_idx().xy();
            const Uint low_index = dispatch_id();
            load_data();

            const Float4 g0 = lighting_guide_->read(low_index);
            const Float4 id0 = lighting_ids_->read(low_index);
            const Bool hit0 = id0.x > 0.5f;
            $if(!hit0) {
                resolved_cur.write(low_index, make_float4(0.f));
                guide_cur.write(low_index, make_float4(0.f));
                ids_cur.write(low_index, make_float4(0.f));
                $return();
            };

            const Float3 n0 = normalize(max(g0.xyz(), make_float3(1e-6f)));
            const Float3 clamp_hi = make_float3(gi_clamp);
            const Int2 max_low = make_int2(cast<int>(low_res.x) - 1, cast<int>(low_res.y) - 1);

            Float3 gi_sum = make_float3(0.f);
            Float ao_sum = 0.f;
            Float gi_weight = 0.f;
            if (filter_radius <= 0) {
                const Float4 raw = lighting_->read(low_index);
                gi_sum = min(max(raw.xyz(), make_float3(0.f)), clamp_hi);
                ao_sum = clamp(raw.w, 0.f, 1.f);
                gi_weight = 1.f;
            } else {
                for (int dy = -filter_radius; dy <= filter_radius; ++dy) {
                    for (int dx = -filter_radius; dx <= filter_radius; ++dx) {
                        const Int2 lp = clamp(make_int2(low_pixel) + make_int2(dx, dy),
                                              make_int2(0), max_low);
                        const Uint li = cast<uint>(lp.y) * low_res.x + cast<uint>(lp.x);
                        const Float4 g1 = lighting_guide_->read(li);
                        const Float4 id1 = lighting_ids_->read(li);
                        const Float3 n1 = normalize(max(g1.xyz(), make_float3(1e-6f)));
                        const Float nd = saturate(dot(n1, n0));
                        const Float nd2 = nd * nd;
                        const Float nd4 = nd2 * nd2;
                        const Float dz = abs(g1.w - g0.w) / max(g0.w, 1e-4f);
                        const Float valid = select(id1.x > 0.5f, 1.f, 0.f);
                        const float spatial = std::exp(-0.30 * static_cast<double>(dx * dx + dy * dy));
                        const Float w = valid * spatial * nd4 * exp(-dz * 28.f);
                        const Float4 raw4 = lighting_->read(li);
                        const Float3 raw = min(max(raw4.xyz(), make_float3(0.f)), clamp_hi);
                        gi_sum += raw * w;
                        ao_sum += clamp(raw4.w, 0.f, 1.f) * w;
                        gi_weight += w;
                    }
                }
            }
            const Float3 current_gi = gi_sum / max(gi_weight, 1e-4f);
            const Float current_ao = ao_sum / max(gi_weight, 1e-4f);
            Float3 final_gi = current_gi;
            Float final_ao = current_ao;

            $if(history_blend < 1.f) {
                const Float2 low_per_full = make_float2(low_res) / make_float2(full_res);
                const Float scale_x = cast<float>(full_res.x) / cast<float>(low_res.x);
                const Float scale_y = cast<float>(full_res.y) / cast<float>(low_res.y);
                const Float footprint_phase = select((param.frame_index & 1u) == 0u, 0.25f, 0.75f);
                const Uint2 full_pixel = make_uint2(
                    min(cast<uint>(floor((cast<float>(low_pixel.x) + footprint_phase) * scale_x)), full_res.x - 1u),
                    min(cast<uint>(floor((cast<float>(low_pixel.y) + footprint_phase) * scale_y)), full_res.y - 1u));
                const Uint full_index = full_pixel.y * full_res.x + full_pixel.x;
                const Float2 mv = param.motion_vectors.read(full_index);
                const Float2 full_center = make_float2(full_pixel) + make_float2(0.5f);
                const Float2 prev_full = full_center - mv;
                const Float2 prev_texel = prev_full * low_per_full - make_float2(0.5f);
                const Bool in_bounds = prev_texel.x >= 0.f && prev_texel.y >= 0.f &&
                                       prev_texel.x <= cast<float>(low_res.x - 1u) &&
                                       prev_texel.y <= cast<float>(low_res.y - 1u);
                $if(in_bounds) {
                    const Float2 base_f = floor(prev_texel);
                    const Int2 base = make_int2(cast<int>(base_f.x), cast<int>(base_f.y));
                    const Float2 frac = prev_texel - base_f;
                    Float3 hist_sum = make_float3(0.f);
                    Float hist_ao_sum = 0.f;
                    Float hist_weight = 0.f;
                    for (int dy = 0; dy < 2; ++dy) {
                        for (int dx = 0; dx < 2; ++dx) {
                            const Int2 pp = clamp(base + make_int2(dx, dy), make_int2(0), max_low);
                            const Uint pi = cast<uint>(pp.y) * low_res.x + cast<uint>(pp.x);
                            const Float4 pg = guide_prev.read(pi);
                            const Float4 pid = ids_prev.read(pi);
                            const Float4 ph = resolved_prev.read(pi);
                            const Float3 pn = normalize(max(pg.xyz(), make_float3(1e-6f)));
                            const Float pnd = saturate(dot(pn, n0));
                            const Float pnd2 = pnd * pnd;
                            const Float pnd4 = pnd2 * pnd2;
                            const Float pdz = abs(pg.w - g0.w) / max(g0.w, 1e-4f);
                            const Float valid = select(pid.x > 0.5f, 1.f, 0.f);
                            const Float wx = dx == 0 ? 1.f - frac.x : frac.x;
                            const Float wy = dy == 0 ? 1.f - frac.y : frac.y;
                            const Float w = wx * wy * valid * pnd4 * exp(-pdz * 32.f);
                            hist_sum += ph.xyz() * w;
                            hist_ao_sum += clamp(ph.w, 0.f, 1.f) * w;
                            hist_weight += w;
                        }
                    }
                    $if(hist_weight > 0.20f) {
                        const Float3 history_gi = clamp(hist_sum / max(hist_weight, 1e-4f),
                                                        make_float3(0.f), clamp_hi);
                        const Float history_ao = clamp(hist_ao_sum / max(hist_weight, 1e-4f), 0.f, 1.f);
                        final_gi = history_gi * (1.f - history_blend) + current_gi * history_blend;
                        final_ao = history_ao * (1.f - history_blend) + current_ao * history_blend;
                    };
                };
            };

            resolved_cur.write(low_index, make_float4(final_gi, final_ao));
            guide_cur.write(low_index, g0);
            ids_cur.write(low_index, id0);
        };

        lighting_resolve_shader_ = device().compile(kernel, "NPR lighting resolve");
        lighting_resolve_shader_.prewarm_compute();
    }

    // Full-resolution composite: primary surface evaluation, full-resolution
    // cel cast shadow, bilateral depth/normal-aware upsampling of half-res
    // GI/AO, ThinOutline-style AA cel bands, AO-driven thresholding, directional
    // depth-tested rim light, specular/reflection, fog, emission and stationary
    // temporal accumulation.
    void compile_composite() noexcept {
        TLightSampler &light_sampler = renderer().light_sampler();
        const bool has_directional_key = has_directional_key_;
        const uint key_light_index = key_light_index_;
        const bool has_env_light = has_env_light_;
        const bool gi_enabled = gi_enabled_;
        const bool shadows = shadows_enabled_;
        const bool taa = taa_active();
        const float gi_strength = gi_strength_;
        const float ambient_strength = ambient_strength_;
        const float albedo_saturation = albedo_saturation_;
        const float shadow_threshold = shadow_threshold_;
        const float lit_threshold = lit_threshold_;
        const float band_softness = band_softness_;
        const float band_aa_scale = band_aa_scale_;
        const float ao_shift = ao_shift_;
        const float key_white_mix = key_white_mix_;
        const float3 shadow_tint = shadow_tint_;
        const float3 half_tint = half_tint_;
        const float3 ambient_tint = ambient_tint_;
        const float3 rim_tint = rim_tint_;
        const float rim_strength = rim_strength_;
        const float rim_max_width = rim_max_width_;
        const float rim_threshold = rim_threshold_;
        const float rim_fade = rim_fade_;
        const float rim_fresnel_inner = rim_fresnel_inner_;
        const float rim_fresnel_outer = rim_fresnel_outer_;
        const float rim_backlight = rim_backlight_;
        const float spec_strength = spec_strength_;
        const float spec_power = spec_power_;
        const float spec_threshold = spec_threshold_;
        const float3 virtual_key_direction = virtual_key_direction_;
        const float sky_exposure = sky_exposure_;
        const float sky_strength = sky_strength_;
        const float sky_gradient_mix = sky_gradient_mix_;
        const float sun_glow = sun_glow_;
        const float3 sky_top = sky_top_;
        const float3 sky_horizon = sky_horizon_;
        const float3 sky_ground = sky_ground_;
        const float fog_density = fog_density_;
        const float emission_strength = emission_strength_;
        const float emission_exposure = emission_exposure_;

        Kernel kernel = [&](Var<GBufferParam> param, Float history_weight, Uint2 full_res, Uint2 low_res,
                            BufferVar<float4> resolved_lighting) {
            Env::instance().clear_global_vars();
            const Uint2 pixel = dispatch_idx().xy();
            const Uint index = dispatch_id();
            TSampler &sampler = renderer().sampler();
            TSensor &camera = scene().sensor();
            sampler->load_data();
            camera->load_data();
            sampler->set_seed(pixel, param.frame_index, Dimension::PathTracing);
            RenderEnv render_env;
            render_env.initial(sampler, param.frame_index, spectrum());
            const SampledWavelengths &swl = render_env.sampled_wavelengths();
            load_data();

            RayDataVar ray_data = frame_buffer().rays().read(index);
            RayVar ray = ray_data->to_ray();
            TriangleHitVar hit = param.visibility_buffer.read(index);
            const Float3 origin = ray->origin();

            // Choose the key light direction/color from real scene lights.
            // The directional sun drives the cel bands when it has energy;
            // otherwise the environment light is used along a fixed virtual
            // key direction so environment-only scenes still get clean bands.
            // Sun and environment energy/color are both derived live from the
            // light sampler, including zero-energy (unlit) scenes.
            Float3 sun_dir = virtual_key_direction;
            Float3 sun_rgb = make_float3(0.f);
            if (has_directional_key) {
                LightSampleContext key_ref;
                key_ref.pos = origin;
                key_ref.ng = make_float3(0.f, 1.f, 0.f);
                key_ref.ns = key_ref.ng;
                LightSample key_sample = light_sampler->sample_wi(
                    SampledLight{key_light_index, 1.f}, key_ref, make_float2(0.5f), swl);
                sun_dir = normalize(key_sample.p_light - key_ref.pos);
                sun_rgb = max(spectrum()->linear_srgb(key_sample.eval.L, swl), make_float3(0.f));
            }
            auto eval_env = [&](const Float3 &dir) {
                Float3 env = make_float3(0.f);
                if (has_env_light) {
                    LightSampleContext ref;
                    ref.pos = origin;
                    ref.ng = dir;
                    ref.ns = dir;
                    LightEval ev = light_sampler->evaluate_miss_wi(ref, dir, swl, LightEvalMode::L);
                    env = max(spectrum()->linear_srgb(ev.L, swl), make_float3(0.f));
                }
                return env;
            };
            Float3 env_avg = make_float3(0.f);
            if (has_env_light) {
                env_avg = (eval_env(make_float3(1.f, 0.f, 0.f)) +
                           eval_env(make_float3(-1.f, 0.f, 0.f)) +
                           eval_env(make_float3(0.f, 1.f, 0.f)) +
                           eval_env(make_float3(0.f, -1.f, 0.f)) +
                           eval_env(make_float3(0.f, 0.f, 1.f)) +
                           eval_env(make_float3(0.f, 0.f, -1.f))) * (1.f / 6.f);
            }
            const Float sun_max = npr_max3(sun_rgb);
            const Float sun_on = select(sun_max > 1e-5f, 1.f, 0.f);
            const Float3 sun_hue = sun_rgb / max(sun_max, 1e-5f);
            const Float3 sun_tint = npr_mix(key_white_mix, sun_hue, make_float3(1.f));
            const Float sun_energy = (1.f - exp(-sun_max)) * sun_on;
            const Float3 sun_light = sun_hue * sun_energy;
            const Float env_max = npr_max3(env_avg);
            const Float env_on = select(env_max > 1e-5f, 1.f, 0.f);
            const Float3 env_hue = env_avg / max(env_max, 1e-5f);
            const Float env_energy = (1.f - exp(-env_max)) * env_on;
            const Float3 env_tint = npr_mix(key_white_mix, env_hue, make_float3(1.f));
            const Float3 env_light = env_hue * env_energy;
            const Bool use_sun_key = sun_on > 0.5f;
            const Float3 key_dir = select(use_sun_key, sun_dir, virtual_key_direction);
            const Float3 key_tint = select(use_sun_key, sun_tint, env_tint);
            const Float key_energy = select(use_sun_key, sun_energy, env_energy);

            // Elevation-compensated stylized key direction (see lighting pass):
            // normalize the sun's horizontal component while keeping its
            // vertical component so raising the sun does not darken vertical
            // character/prop surfaces. Cast shadows and specular highlights
            // continue to use the real key_dir.
            auto stylize_key_direction = [&](const Float3 &dir) {
                const Float3 up = make_float3(0.f, 1.f, 0.f);
                const Float3 horizontal = dir - up * dir.y;
                const Float horizontal_len = length(horizontal);
                return select(horizontal_len > 1e-4f,
                              horizontal / max(horizontal_len, 1e-4f) + up * dir.y,
                              dir);
            };
            const Float3 compensated_key_dir = select(use_sun_key, stylize_key_direction(key_dir), key_dir);

            auto sky_radiance = [&](const Float3 &dir, bool include_sun) {
                const Float3 env = eval_env(dir);
                const Float3 env_display = make_float3(1.f) - exp(-env * sky_exposure);
                const Float up = npr_smoothstep(0.0f, 0.24f, dir.y);
                Float3 gradient = npr_mix(up, sky_horizon, sky_top);
                const Float below = npr_smoothstep(0.0f, 0.25f, -dir.y);
                gradient = npr_mix(below, gradient, sky_ground);
                // Stylized gradient is modulated by live environment energy
                // and hue, so the sky faithfully follows the environment light.
                Float3 sky = npr_mix(sky_gradient_mix, env_display, gradient * env_light) * sky_strength;
                if (include_sun) {
                    const Float cos_sun = dot(dir, sun_dir);
                    const Float cp = saturate(cos_sun);
                    const Float cp2 = cp * cp;
                    const Float cp4 = cp2 * cp2;
                    const Float cp8 = cp4 * cp4;
                    const Float cp16 = cp8 * cp8;
                    const Float cp32 = cp16 * cp16;
                    const Float halo = cp32 * 0.55f + cp8 * 0.10f;
                    const Float disc = npr_smoothstep(0.9980f, 0.9992f, cos_sun);
                    // Solar glow belongs to the actual directional light only:
                    // an environment-only scene has no fake sun disc.
                    sky += sun_light * ((halo + disc) * sun_glow);
                }
                return sky;
            };
            Bool is_hit = hit->is_hit();
            $if(!is_hit) {
                const Float3 dir = ray->direction();
                Float3 sky = sky_radiance(dir, true);
                const Float3 safe_sky = max(sky, make_float3(0.f));
                if (!taa) history_[0]->write(index, make_float4(safe_sky, 1.f));
                surface_->write(index, make_float4(safe_sky, 1.f));
                $return();
            };

            Interaction it = pipeline()->geometry().compute_surface_interaction(hit, ray);
            Float3 N = normalize(it.shading.normal());
            N = select(dot(N, it.wo) < 0.f, -N, N);
            const Float3 V = normalize(it.wo);
            const Float depth = dot(it.pos - origin, ray->direction());
            const Uint inst = min(hit.inst_id, instance_npr_count_ - 1u);
            const Uint table_base = inst * npr_table_stride;
            const Float4 row0 = instance_npr_.read(table_base);
            const Float4 row1 = instance_npr_.read(table_base + 1u);
            const Float4 row2 = instance_npr_.read(table_base + 2u);
            const Float4 row3 = instance_npr_.read(table_base + 3u);
            const Float domain = row0.x;
            const Uint flags = cast<uint>(row0.y + 0.5f);
            const Float shade_bias = row0.z;

            auto surface_albedo_split = [&](const Interaction &sit, Float3 &diffuse, Float3 &specular,
                                            Float &roughness) {
                Float3 d = make_float3(0.6f);
                Float3 s = make_float3(0.f);
                Float r = 0.5f;
                $if(sit.has_material()) {
                    scene().materials().dispatch(sit.material_id(), [&](const Material *material) {
                        MaterialEvaluator evaluator = material->create_evaluator(sit, swl);
                        SampledSpectrum d_spec{swl.dimension()}, s_spec{swl.dimension()};
                        evaluator.albedo_split(sit.wo, d_spec, s_spec);
                        d = max(spectrum()->linear_srgb(d_spec, swl), make_float3(0.f));
                        s = max(spectrum()->linear_srgb(s_spec, swl), make_float3(0.f));
                        SampledSpectrum reuse_d{swl.dimension()}, reuse_s{swl.dimension()};
                        Float2 reuse_r = make_float2(0.5f);
                        evaluator.reuse_material(reuse_d, reuse_s, reuse_r);
                        r = clamp(reuse_r.x, 0.02f, 1.f);
                    });
                };
                diffuse = d;
                specular = s;
                roughness = r;
            };
            auto stylize_albedo = [&](const Float3 &source) {
                const Float3 clamped = min(max(source, make_float3(0.02f)), make_float3(1.f));
                const Float luma = dot(clamped, make_float3(0.2126f, 0.7152f, 0.0722f));
                return min(max(luma + (clamped - luma) * albedo_saturation, make_float3(0.f)),
                           make_float3(1.f));
            };
            // Diffuse bounce light must not be added to glossy/metallic lobes:
            // a one-sample hemisphere ray on a smooth metal surface otherwise
            // shows up as saturated colored speckles.
            auto stylize_diffuse = [&](const Float3 &source) {
                const Float3 clamped = min(max(source, make_float3(0.f)), make_float3(1.f));
                const Float luma = dot(clamped, make_float3(0.2126f, 0.7152f, 0.0722f));
                return min(max(luma + (clamped - luma) * albedo_saturation, make_float3(0.f)),
                           make_float3(1.f));
            };
            auto surface_emission = [&](const Interaction &sit) {
                Float3 result = make_float3(0.f);
                $if(sit.has_emission()) {
                    LightSampleContext eref;
                    eref.pos = origin;
                    eref.ng = ray->direction();
                    eref.ns = eref.ng;
                    LightEval ee = light_sampler->evaluate_hit_wi(eref, sit, swl, LightEvalMode::L);
                    Float3 er = max(spectrum()->linear_srgb(ee.L, swl), make_float3(0.f)) * emission_strength;
                    result = make_float3(1.f) - exp(-er * emission_exposure);
                };
                return result;
            };
            Float3 surface_diffuse = make_float3(0.6f);
            Float3 surface_specular = make_float3(0.f);
            Float surface_roughness = 0.5f;
            surface_albedo_split(it, surface_diffuse, surface_specular, surface_roughness);
            const Float3 albedo = stylize_albedo(surface_diffuse + surface_specular);
            const Float3 diffuse_albedo = stylize_diffuse(surface_diffuse);
            const Float3 emission = surface_emission(it);
            const Float spec_luma = dot(max(surface_specular, make_float3(0.f)),
                                        make_float3(0.2126f, 0.7152f, 0.0722f));
            const Float smoothness = saturate(1.f - surface_roughness);
            // Material-aware gloss: rough cloth/skin keeps its painted texture
            // details instead of getting a uniform synthetic white highlight;
            // smooth surfaces get a crisp highlight and a blurred env reflection.
            const Float highlight_gate = 1.f - npr_smoothstep(0.20f, 0.60f, surface_roughness);
            const Float reflection_gate = (1.f - npr_smoothstep(0.30f, 0.85f, surface_roughness)) *
                                          smoothness * smoothness;
            const Float material_spec = saturate(spec_luma * 20.f);

            // Sample the low-resolution GI/AO guides at the full-resolution
            // pixel center. The raw instance-ID gate was a source of seams
            // between split meshes; normal and relative-depth weights are
            // smooth, and the relaxed neighbourhood fallback keeps nearest
            // valid data instead of defaulting to "lit/unoccluded".
            const Float low_per_full_x = cast<float>(low_res.x) / cast<float>(full_res.x);
            const Float low_per_full_y = cast<float>(low_res.y) / cast<float>(full_res.y);
            const Float low_x = (cast<float>(pixel.x) + 0.5f) * low_per_full_x - 0.5f;
            const Float low_y = (cast<float>(pixel.y) + 0.5f) * low_per_full_y - 0.5f;
            const Float low_floor_x = floor(low_x);
            const Float low_floor_y = floor(low_y);
            const Int2 base_low = make_int2(cast<int>(low_floor_x), cast<int>(low_floor_y));
            const Float2 low_frac = make_float2(low_x - low_floor_x, low_y - low_floor_y);
            const Int2 low_max = make_int2(cast<int>(low_res.x) - 1, cast<int>(low_res.y) - 1);

            auto bilateral_weight = [&](const Float4 &hg, const Float4 &hid) {
                const Float valid = select(hid.x > 0.5f, 1.f, 0.f);
                const Float nd = saturate(dot(normalize(max(hg.xyz(), make_float3(1e-6f))), N));
                const Float nd2 = nd * nd;
                const Float nd4 = nd2 * nd2;
                const Float nw = nd4 * nd4;
                const Float dz = abs(hg.w - depth) / max(depth, 1e-4f);
                const Float dw = exp(-dz * 40.f);
                return valid * nw * dw;
            };

            Float3 accum_rgb = make_float3(0.f);
            Float accum_ao = 0.f;
            Float weight_sum = 0.f;
            for (int dy = 0; dy < 2; ++dy) {
                for (int dx = 0; dx < 2; ++dx) {
                    const Int2 lp = clamp(base_low + make_int2(dx, dy), make_int2(0, 0), low_max);
                    const Uint li = cast<uint>(lp.y) * low_res.x + cast<uint>(lp.x);
                    const Float4 hg = lighting_guide_->read(li);
                    const Float4 hid = lighting_ids_->read(li);
                    const Float wx = dx == 0 ? 1.f - low_frac.x : low_frac.x;
                    const Float wy = dy == 0 ? 1.f - low_frac.y : low_frac.y;
                    const Float w = wx * wy * bilateral_weight(hg, hid);
                    const Float4 hl = resolved_lighting.read(li);
                    accum_rgb += hl.xyz() * w;
                    accum_ao += clamp(hl.w, 0.f, 1.f) * w;
                    weight_sum += w;
                }
            }

            Float3 indirect = make_float3(0.f);
            Float ambient_occlusion = 1.f;
            $if(weight_sum > 1e-4f) {
                indirect = accum_rgb / weight_sum;
                ambient_occlusion = clamp(accum_ao / weight_sum, 0.f, 1.f);
            } $else {
                Float best = 0.f;
                Uint best_index = cast<uint>(clamp(base_low.y, 0, low_max.y)) * low_res.x +
                                  cast<uint>(clamp(base_low.x, 0, low_max.x));
                for (int dy = -1; dy <= 1; ++dy) {
                    for (int dx = -1; dx <= 1; ++dx) {
                        const Int2 lp = clamp(base_low + make_int2(dx, dy), make_int2(0, 0), low_max);
                        const Uint li = cast<uint>(lp.y) * low_res.x + cast<uint>(lp.x);
                        const Float4 hg = lighting_guide_->read(li);
                        const Float4 hid = lighting_ids_->read(li);
                        const Float valid = select(hid.x > 0.5f, 1.f, 0.f);
                        const Float nd = saturate(dot(normalize(max(hg.xyz(), make_float3(1e-6f))), N));
                        const Float dz = abs(hg.w - depth) / max(depth, 1e-4f);
                        const Float score = valid * nd * nd * exp(-dz * 12.5f);
                        $if(score > best) {
                            best = score;
                            best_index = li;
                        };
                    }
                }
                $if(best > 0.01f) {
                    const Float4 hl = resolved_lighting.read(best_index);
                    indirect = hl.xyz();
                    ambient_occlusion = clamp(hl.w, 0.f, 1.f);
                };
            };

            // Full-resolution cast shadow. Only the key light direction is
            // queried; the visibility is converted to half-Lambert ramp space
            // (LinearToDotProductSpace) and combined with min(T, T_shadow), so
            // shadow edges are one-pixel crisp and never half-res soft bands.
            Float shadow_visibility = 1.f;
            if (shadows) {
                $if((flags & uint(NprFlagReceiveShadow)) != 0u) {
                    const Float shadow_far = scene().device_world_diameter() * 2.f + 10.f;
                    // Offset along the smooth shading normal (not the faceted
                    // geometric normal) so curved low-poly meshes do not
                    // self-shadow along triangle boundaries near the terminator.
                    const Float shadow_bias = max(1e-3f, depth * 1e-3f);
                    RayVar shadow_ray = make_ray(it.pos + N * shadow_bias, key_dir, shadow_far);
                    Bool occluded = pipeline()->geometry().trace_occlusion(shadow_ray);
                    shadow_visibility = select(occluded, 0.f, 1.f);
                };
            };

            const Float ndl = dot(N, key_dir);
            const Float ndv = saturate(dot(N, V));
            // Asset-free flat-face approximation: compress the vertical light
            // component on face-domain materials so the cel shadow sweeps more
            // horizontally across the face (world/camera up fallback).
            Float3 shade_dir = compensated_key_dir;
            $if(abs(domain - 1.f) < 0.5f) {
                const Float3 up = camera->device_up();
                shade_dir = normalize(shade_dir - up * (dot(shade_dir, up) * 0.65f));
            };
            Float T = saturate(dot(N, shade_dir) * 0.5f + 0.5f + shade_bias);

            // Approximate fwidth(T) from full-resolution guides so cel edges
            // receive a resolution-independent ~1px smoothstep transition even
            // in a compute pass without hardware screen-space derivatives.
            Float T_right = T;
            Float T_up = T;
            $if(pixel.x + 1u < full_res.x) {
                const Uint j = index + 1u;
                const Float4 ng = guide_->read(j);
                const Float4 nid = ids_->read(j);
                $if(nid.x > 0.5f && abs(ng.w - depth) / max(depth, 1e-4f) < 0.05f) {
                    const Float3 nN = normalize(max(ng.xyz(), make_float3(1e-6f)));
                    T_right = saturate(dot(nN, shade_dir) * 0.5f + 0.5f + shade_bias);
                };
            };
            $if(pixel.y + 1u < full_res.y) {
                const Uint j = index + full_res.x;
                const Float4 ng = guide_->read(j);
                const Float4 nid = ids_->read(j);
                $if(nid.x > 0.5f && abs(ng.w - depth) / max(depth, 1e-4f) < 0.05f) {
                    const Float3 nN = normalize(max(ng.xyz(), make_float3(1e-6f)));
                    T_up = saturate(dot(nN, shade_dir) * 0.5f + 0.5f + shade_bias);
                };
            };
            const Float grad_T = min(abs(T_right - T) + abs(T_up - T), 0.20f);
            const Float soft = min(max(band_softness * 0.5f, grad_T * 0.5f * band_aa_scale), 0.20f);

            // AO only shifts cel thresholds (pushing quietly lit grazing and
            // contact regions toward the shadow band) and attenuates indirect
            // light; it is never multiplied into albedo.
            const Float ao_amount = (1.f - ambient_occlusion) * row3.x;
            const Float ao_env = 1.f - ao_amount;
            T = saturate(T - ao_shift * ao_amount * row3.y);
            const Float T_shadow = cos(clamp(shadow_visibility, 0.f, 1.f) * 3.14159265358979323846f) *
                                       (-0.5f) +
                                   0.5f;
            T = min(T, T_shadow);

            const Float edge_shadow = 0.5f * shadow_threshold + 0.5f;
            const Float edge_lit = 0.5f * lit_threshold + 0.5f;
            const Float shadow_w = 1.f - npr_smoothstep(edge_shadow - soft, edge_shadow + soft, T);
            const Float lit_w = npr_smoothstep(edge_lit - soft, edge_lit + soft, T);
            const Float half_w = max(1.f - shadow_w - lit_w, 0.f);

            const Float3 lit_light = key_tint;
            Float3 half_light = key_tint * half_tint * 0.64f + shadow_tint * 0.08f;
            Float3 shadow_light = shadow_tint * 0.56f;
            // Skin / face receive warmer, slightly lifted ramp tints instead of
            // the cool purple body shadow used for clothing and props.
            const Float is_face_or_skin = max(select(abs(domain - 1.f) < 0.5f, 1.f, 0.f),
                                              select(abs(domain - 4.f) < 0.5f, 1.f, 0.f));
            const Float skin_mix = is_face_or_skin * 0.6f;
            half_light = npr_mix(skin_mix, half_light, key_tint * make_float3(0.74f, 0.58f, 0.54f));
            shadow_light = npr_mix(skin_mix, shadow_light, key_tint * make_float3(0.40f, 0.27f, 0.25f));
            const Float3 direct = (lit_w * lit_light + half_w * half_light + shadow_w * shadow_light) * key_energy;

            // Ambient illumination comes from the live environment light.
            // Its color and energy are preserved (zero-energy environments add
            // nothing), while ambient_strength/ambient_tint retain art control.
            const Float3 ambient_light = env_avg * env_on;
            Float3 color = albedo * direct +
                           albedo * ambient_tint * ambient_light * (ambient_strength * ao_env);

            // Material-aware stylized specular highlight. Roughness controls both
            // width and strength so cloth/skin no longer looks oily/plastic.
            if (spec_strength > 0.f) {
                const Float3 H = normalize(key_dir + V);
                const Float ndh = saturate(dot(N, H));
                const Float power = max(spec_power * (0.25f + 1.75f * smoothness * smoothness), 2.f);
                const Float spec_raw = pow(ndh, power);
                const Float spec_w = npr_smoothstep(spec_threshold - 0.06f, spec_threshold + 0.06f, spec_raw);
                const Float spec_vis = key_energy * max(1.f - shadow_w, 0.f) * shadow_visibility * row3.z;
                const Float3 spec_hue = surface_specular / max(spec_luma, 1e-4f);
                const Float3 spec_col = npr_mix(0.65f, key_tint, make_float3(1.f)) *
                                        npr_mix(0.35f, make_float3(1.f), spec_hue);
                color += spec_col * (spec_w * spec_vis * spec_strength * highlight_gate * material_spec);

                // Smooth materials reflect the stylized environment along the
                // mirror direction; roughness blends it toward the normal and
                // weakens it, while rough painted cloth receives effectively none.
                if (has_env_light) {
                    const Float3 R = normalize(2.f * dot(V, N) * N - V);
                    const Float3 blurred_R = normalize(npr_mix(smoothness, N, R));
                    const Float3 env_reflect = sky_radiance(blurred_R, false);
                    color += env_reflect * surface_specular *
                             (reflection_gate * spec_strength * material_spec * row3.z *
                              (0.5f + 0.5f * saturate(1.f - ndv)));
                }
            }

            // Directional depth-tested rim light (MooaToon-style screen-space
            // offset along the key light, with lilToon/ZZZ directional and
            // backlight gates). Full-resolution depth keeps it free of the
            // half-res block seams and it disappears behind real occluders.
            if (rim_strength > 0.f) {
                $if(row2.y > 0.01f && (flags & uint(NprFlagRim)) != 0u) {
                    const Float3 cam_right = camera->device_right();
                    const Float3 cam_up = camera->device_up();
                    const Float2 raw_dir = make_float2(dot(key_dir, cam_right), -dot(key_dir, cam_up));
                    const Float dir_len2 = dot(raw_dir, raw_dir);
                    const Float2 screen_dir = select(dir_len2 > 1e-8f,
                                                     raw_dir / sqrt(max(dir_len2, 1e-8f)),
                                                     make_float2(0.f));
                    const Float width_px = rim_max_width * row1.w * row1.w *
                                           (cast<float>(full_res.y) / 1080.f);
                    const Int2 offset = make_int2(cast<int>(floor(screen_dir.x * width_px + 0.5f)),
                                                  cast<int>(floor(screen_dir.y * width_px + 0.5f)));
                    const Int2 max_res = make_int2(cast<int>(full_res.x) - 1, cast<int>(full_res.y) - 1);
                    const Int2 q = clamp(make_int2(cast<int>(pixel.x), cast<int>(pixel.y)) + offset,
                                         make_int2(0), max_res);
                    const Uint q_index = cast<uint>(q.y) * full_res.x + cast<uint>(q.x);
                    const Float4 qg = guide_->read(q_index);
                    const Float4 qid = ids_->read(q_index);
                    const Float qdepth = select(qid.x > 0.5f, qg.w, 1.0e4f);
                    const Float depth_fade = saturate((qdepth - depth - rim_threshold) /
                                                      max(rim_fade, 1e-5f));
                    const Float fresnel = npr_smoothstep(rim_fresnel_inner, rim_fresnel_outer, 1.f - ndv);
                    const Float ln = saturate(ndl * 0.5f + 0.5f);
                    const Float back_gate = pow(saturate(1.f - ln), 2.f) * rim_backlight * row2.z;
                    const Float side_gate = max(ln, back_gate);
                    const Float shadow_gate = 1.f + saturate(row2.w) * (shadow_visibility - 1.f);
                    const Float ao_gate = 1.f - 0.5f * ao_amount;
                    const Float rim_w = fresnel * depth_fade * side_gate * shadow_gate * ao_gate *
                                        row2.x * row2.y;
                    const Float3 rim_col = npr_mix(0.55f, key_tint, rim_tint);
                    color += rim_col * (rim_w * rim_strength * key_energy);
                };
            }

            if (gi_enabled) {
                color += diffuse_albedo * indirect * (gi_strength * ao_env);
            }

            // Optional depth fog into the stylized horizon color. The fog
            // contribution also follows the environment light energy.
            if (fog_density > 0.f) {
                const Float fog = 1.f - exp(-depth * fog_density);
                color = npr_mix(fog, color, sky_horizon * env_light * sky_strength);
            }

            color += emission;

            // Legacy stationary accumulation is only used when TAA is off;
            // otherwise the outline/post pass resolves final color against the
            // motion-reprojected ping-pong history.
            if (!taa) {
                $if(history_weight > 0.f) {
                    const Float3 previous = history_[0]->read(index).xyz();
                    color = previous + (color - previous) * history_weight;
                };
                history_[0]->write(index, make_float4(color, 1.f));
            }
            surface_->write(index, make_float4(color, 1.f));
        };

        composite_shader_ = device().compile(kernel, "NPR composite");
        composite_shader_.prewarm_compute();
    }

    // Full-resolution edge-measure pass (ThinOutline style): crease is a
    // second-order normal difference that cancels constant smooth curvature,
    // silhouette is a symmetric world-space polyline distance that ignores
    // object/instance IDs and rejects grazing-plane false positives.
    void compile_outline_mask() noexcept {
        const float normal_threshold = outline_normal_threshold_;
        // Software SDF hit depths carry more per-pixel reconstruction error
        // than hardware triangle hits; raise the silhouette threshold floor
        // so flat/grazing surfaces do not sprout dashed false lines.
        const float depth_threshold = device().software_trace()
                                          ? std::max(outline_depth_threshold_, 0.05f)
                                          : outline_depth_threshold_;

        Kernel kernel = [&](Var<GBufferParam> param, Uint2 res) {
            Env::instance().clear_global_vars();
            const Uint2 pixel = dispatch_idx().xy();
            const Uint index = dispatch_id();
            load_data();
            const Float4 gC = guide_->read(index);
            const Float4 idC = ids_->read(index);
            $if(idC.x <= 0.5f) {
                outline_mask_->write(index, make_float4(0.f));
                $return();
            };
            const Int2 p = make_int2(pixel);
            const Int2 max_px = make_int2(cast<int>(res.x) - 1, cast<int>(res.y) - 1);
            auto idx_at = [&](Int2 q) {
                const Int2 c = clamp(q, make_int2(0), max_px);
                return cast<uint>(c.y) * res.x + cast<uint>(c.x);
            };
            const Uint jL = idx_at(p - make_int2(1, 0));
            const Uint jR = idx_at(p + make_int2(1, 0));
            const Uint jU = idx_at(p + make_int2(0, 1));
            const Uint jD = idx_at(p - make_int2(0, 1));
            const Float4 gL = guide_->read(jL);
            const Float4 gR = guide_->read(jR);
            const Float4 gU = guide_->read(jU);
            const Float4 gD = guide_->read(jD);
            const Float4 idL = ids_->read(jL);
            const Float4 idR = ids_->read(jR);
            const Float4 idU = ids_->read(jU);
            const Float4 idD = ids_->read(jD);

            const Float3 nC = normalize(max(gC.xyz(), make_float3(1e-6f)));
            const Float depthC = gC.w;
            const Float inv_depthC = 1.f / max(depthC, 1e-4f);
            auto same_surface = [&](const Float4 &g, const Float4 &id) {
                const Bool hit = id.x > 0.5f;
                const Bool same_inst = abs(id.w - idC.w) < 0.5f;
                const Bool depth_ok = abs(g.w - depthC) * inv_depthC < 0.05f;
                return hit && same_inst && depth_ok;
            };
            const Uint instC = min(cast<uint>(max(idC.w, 0.f)), instance_npr_count_ - 1u);
            const Uint flagsC = cast<uint>(instance_npr_.read(instC * npr_table_stride).y + 0.5f);
            const Bool skip_crease = (flagsC & uint(NprFlagSkipInnerCrease)) != 0u;

            auto crease_axis = [&](const Float4 &gO, const Float4 &idO,
                                   const Float4 &gN, const Float4 &idN) {
                Float strength = 0.f;
                $if(!skip_crease && same_surface(gO, idO) && same_surface(gN, idN)) {
                    const Float3 nO = normalize(max(gO.xyz(), make_float3(1e-6f)));
                    const Float3 nN = normalize(max(gN.xyz(), make_float3(1e-6f)));
                    const Float3 cCN = cross(nC, nN);
                    const Float3 cOC = cross(nO, nC);
                    const Float m = min(length(cCN - cOC), length(cCN));
                    strength = saturate((m - normal_threshold) * 4.f);
                };
                return strength;
            };

            auto world_pos = [&](Int2 q, const Float4 &g) {
                const Uint j = idx_at(q);
                RayDataVar rd = frame_buffer().rays().read(j);
                RayVar r = rd->to_ray();
                return r->origin() + r->direction() * g.w;
            };
            auto dist_point_line = [&](const Float3 &pt, const Float3 &a, const Float3 &b) {
                const Float3 ab = b - a;
                const Float len = sqrt(max(dot(ab, ab), 1e-12f));
                return select(len > 1e-5f, length(cross(pt - a, ab)) / max(len, 1e-6f), 0.f);
            };
            auto eval_silhouette = [&](Int2 d, const Float4 &gN, const Float4 &idN,
                                       const Float4 &gO, const Float4 &idO) {
                Float strength = 0.f;
                $if(idN.x <= 0.5f) {
                    strength = 1.f;
                } $else {
                    const Float rel = (gN.w - depthC) * inv_depthC;
                    $if(rel > 0.008f) {
                        const Int2 pO = p - d;
                        const Int2 pN = p + d;
                        const Int2 pF = p + d + d;
                        const Float3 PC = world_pos(p, gC);
                        const Float3 PN = world_pos(pN, gN);
                        Float m = 0.f;
                        Bool has_term = false;
                        $if(idO.x > 0.5f) {
                            const Float3 PO = world_pos(pO, gO);
                            m = dist_point_line(PN, PO, PC);
                            has_term = true;
                        };
                        const Uint jF = idx_at(pF);
                        const Float4 gF = guide_->read(jF);
                        const Float4 idF = ids_->read(jF);
                        $if(idF.x > 0.5f) {
                            const Float3 PF = world_pos(pF, gF);
                            const Float t2 = dist_point_line(PC, PF, PN);
                            m = select(has_term, min(m, t2), t2);
                            has_term = true;
                        };
                        const Float m_norm = select(has_term, m * inv_depthC, rel);
                        strength = saturate((m_norm - depth_threshold) * 50.f);
                    };
                };
                return strength;
            };

            const Float sil_h = max(eval_silhouette(make_int2(1, 0), gR, idR, gL, idL),
                                    eval_silhouette(make_int2(-1, 0), gL, idL, gR, idR));
            const Float sil_v = max(eval_silhouette(make_int2(0, 1), gU, idU, gD, idD),
                                    eval_silhouette(make_int2(0, -1), gD, idD, gU, idU));
            const Float silhouette = max(sil_h, sil_v);
            const Float crease_h = crease_axis(gL, idL, gR, idR);
            const Float crease_v = crease_axis(gD, idD, gU, idU);
            const Float crease = select(silhouette > 0.0001f, 0.f, max(crease_h, crease_v));
            outline_mask_->write(index, make_float4(silhouette, crease, 0.f, 0.f));
        };

        outline_mask_shader_ = device().compile(kernel, "NPR outline mask");
        outline_mask_shader_.prewarm_compute();
    }

    void compile_outline() noexcept {
        const bool outline = outline_enabled_;
        const bool post = post_enabled_;
        const bool taa = taa_active();
        const float outline_width = outline_width_;
        const float outline_strength = outline_strength_;
        const float vignette = vignette_;
        const float grain = grain_;

        Kernel kernel = [&](Var<GBufferParam> param, Uint frame_index, Uint2 res,
                            BufferVar<float4> history_cur, BufferVar<float4> history_prev,
                            Float history_weight) {
            Env::instance().clear_global_vars();
            const Uint2 pixel = dispatch_idx().xy();
            const Uint index = dispatch_id();
            Float3 color = max(surface_->read(index).xyz(), make_float3(0.f));

            // Fast TAA resolve: one full-resolution pass merged into the
            // existing outline/post shader. It runs before ink and post grain
            // so outlines stay analytically anti-aliased and grain is never
            // accumulated into history.
            if (taa) {
                TSensor &camera = scene().sensor();
                camera->load_data();
                const Int2 p = make_int2(pixel);
                const Int2 max_px = make_int2(cast<int>(res.x) - 1, cast<int>(res.y) - 1);
                const Float4 g_c = guide_->read(index);
                const Float4 id_c = ids_->read(index);
                const Bool hit_c = id_c.x > 0.5f;
                const Float depth = select(hit_c, g_c.w, 1.0e4f);

                // Motion vectors are measured at the jittered primary sample
                // against the previous (unjittered) camera. Subtract them from
                // the pixel center, not from the jittered film position.
                Float2 mv = param.motion_vectors.read(index);
                const Float2 center = make_float2(pixel) + make_float2(0.5f);
                $if(!hit_c) {
                    RayDataVar ray_data = param.rays.read(index);
                    RayVar ray = ray_data->to_ray();
                    const Float3 far_point = camera->prev_device_position() + 10000.f * ray->direction();
                    const Float2 film = center + select(param.camera_jitter != 0u,
                                                         primary_jitter(frame_index),
                                                         make_float2(0.f));
                    const Bool sky_front = camera->prev_linear_depth(far_point) > 0.f;
                    mv = select(sky_front,
                                film - camera->prev_raster_coord(far_point).xy(),
                                make_float2(1.0e6f));
                };
                const Float2 prev_px = center - mv;
                const Bool in_bounds = param.motion_history_valid != 0u &&
                                       prev_px.x >= 0.f && prev_px.y >= 0.f &&
                                       prev_px.x <= cast<float>(res.x) &&
                                       prev_px.y <= cast<float>(res.y);

                // 5-tap cross neighborhood clamp restricted to the same
                // surface: cel band boundaries on one surface keep their full
                // range, while silhouette neighbors cannot leak across depth.
                Float3 lo = color;
                Float3 hi = color;
                for (int tap = 0; tap < 4; ++tap) {
                    const Int2 off = tap == 0 ? make_int2(1, 0)
                                     : tap == 1 ? make_int2(-1, 0)
                                     : tap == 2 ? make_int2(0, 1)
                                                : make_int2(0, -1);
                    const Int2 q = clamp(p + off, make_int2(0), max_px);
                    const Uint qi = cast<uint>(q.y) * res.x + cast<uint>(q.x);
                    const Float4 g_n = guide_->read(qi);
                    const Float4 id_n = ids_->read(qi);
                    const Bool hit_n = id_n.x > 0.5f;
                    const Bool same_depth = abs(g_n.w - depth) <= max(depth, 1e-4f) * 0.05f &&
                                            abs(id_n.w - id_c.w) < 0.5f;
                    const Bool same = (hit_c && hit_n && same_depth) || (!hit_c && !hit_n);
                    const Float3 nc = max(surface_->read(qi).xyz(), make_float3(0.f));
                    $if(same) {
                        lo = min(lo, nc);
                        hi = max(hi, nc);
                    };
                };

                $if(history_weight < 1.f && in_bounds) {
                    const Int2 nearest = clamp(
                        make_int2(cast<int>(floor(prev_px.x)), cast<int>(floor(prev_px.y))),
                        make_int2(0), max_px);
                    const Float4 hist_center = history_prev.read(
                        cast<uint>(nearest.y) * res.x + cast<uint>(nearest.x));
                    const Bool depth_ok =
                        (hit_c && abs(hist_center.w - depth) <= max(depth, 1e-4f) * 0.08f) ||
                        (!hit_c && hist_center.w > 5.0e3f);
                    $if(depth_ok) {
                        const Float2 t = prev_px - make_float2(0.5f);
                        const Float2 f = floor(t);
                        const Int2 i0 = make_int2(cast<int>(f.x), cast<int>(f.y));
                        const Float2 frac = t - f;
                        auto sample_history = [&](Int2 q) {
                            const Int2 c = clamp(q, make_int2(0), max_px);
                            return history_prev.read(
                                cast<uint>(c.y) * res.x + cast<uint>(c.x)).xyz();
                        };
                        const Float3 h00 = sample_history(i0);
                        const Float3 h10 = sample_history(make_int2(i0.x + 1, i0.y));
                        const Float3 h01 = sample_history(make_int2(i0.x, i0.y + 1));
                        const Float3 h11 = sample_history(make_int2(i0.x + 1, i0.y + 1));
                        const Float3 h0 = h00 + (h10 - h00) * frac.x;
                        const Float3 h1 = h01 + (h11 - h01) * frac.x;
                        const Float3 history_color = clamp(h0 + (h1 - h0) * frac.y, lo, hi);
                        color = history_color + (color - history_color) * history_weight;
                    };
                };
                // Store pre-ink color and linear view depth (alpha) for next
                // frame's disocclusion check.
                history_cur.write(index, make_float4(color, depth));
            }

            if (outline && outline_strength > 0.f) {
                const Float4 id0 = ids_->read(index);
                $if(id0.x > 0.5f) {
                    const Uint inst = min(cast<uint>(max(id0.w, 0.f)), instance_npr_count_ - 1u);
                    const Uint base = inst * npr_table_stride;
                    const Float4 row0 = instance_npr_.read(base);
                    const Float4 row1 = instance_npr_.read(base + 1u);
                    const Uint flags = cast<uint>(row0.y + 0.5f);
                    $if((flags & uint(NprFlagOutline)) != 0u && row0.w > 0.01f) {
                        const Float max_x = cast<float>(res.x - 1u);
                        const Float max_y = cast<float>(res.y - 1u);
                        auto edge_coverage = [&](const Float4 &m) {
                            return max(m.x, m.y * 0.55f);
                        };
                        auto sample_cov = [&](Float2 pos) {
                            const Float2 pc = clamp(pos, make_float2(0.f), make_float2(max_x, max_y));
                            const Float2 f = floor(pc);
                            const Int2 i0 = make_int2(cast<int>(f.x), cast<int>(f.y));
                            const Int2 i1 = make_int2(min(i0.x + 1, cast<int>(res.x) - 1),
                                                      min(i0.y + 1, cast<int>(res.y) - 1));
                            const Float2 t = pc - f;
                            const Uint j00 = cast<uint>(i0.y) * res.x + cast<uint>(i0.x);
                            const Uint j10 = cast<uint>(i0.y) * res.x + cast<uint>(i1.x);
                            const Uint j01 = cast<uint>(i1.y) * res.x + cast<uint>(i0.x);
                            const Uint j11 = cast<uint>(i1.y) * res.x + cast<uint>(i1.x);
                            const Float c00 = edge_coverage(outline_mask_->read(j00));
                            const Float c10 = edge_coverage(outline_mask_->read(j10));
                            const Float c01 = edge_coverage(outline_mask_->read(j01));
                            const Float c11 = edge_coverage(outline_mask_->read(j11));
                            const Float cx0 = c00 + t.x * (c10 - c00);
                            const Float cx1 = c01 + t.x * (c11 - c01);
                            return cx0 + t.y * (cx1 - cx0);
                        };
                        const Float2 center = make_float2(pixel);
                        // 2x2 subpixel coverage of the continuous edge mask.
                        const Float cov00 = sample_cov(center + make_float2(-0.25f, -0.25f));
                        const Float cov10 = sample_cov(center + make_float2(0.25f, -0.25f));
                        const Float cov01 = sample_cov(center + make_float2(-0.25f, 0.25f));
                        const Float cov11 = sample_cov(center + make_float2(0.25f, 0.25f));
                        Float coverage = (cov00 + cov10 + cov01 + cov11) * 0.25f;
                        const Float width_px = max(outline_width * row0.w * (cast<float>(res.y) / 1080.f), 0.05f);
                        if (outline_width > 1.05f) {
                            const Float r = max(min((width_px - 1.f) * 0.5f, 6.f), 0.f);
                            coverage = max(coverage, sample_cov(center + make_float2(r, 0.f)));
                            coverage = max(coverage, sample_cov(center + make_float2(-r, 0.f)));
                            coverage = max(coverage, sample_cov(center + make_float2(0.f, r)));
                            coverage = max(coverage, sample_cov(center + make_float2(0.f, -r)));
                        }
                        // Gamma-corrected coverage removes diagonal beading and
                        // keeps thin lines visually consistent after tone-mapping.
                        const Float alpha_raw = saturate(coverage * outline_strength);
                        const Float alpha = 1.f - pow(max(1.f - alpha_raw, 0.f), 2.2f);
                        color = npr_mix(alpha, color, row1.xyz());
                    };
                };
            }

            if (post) {
                const Float2 uv = (make_float2(pixel) + 0.5f) / make_float2(res);
                const Float2 q = uv - make_float2(0.5f);
                const Float vig = 1.f - vignette * dot(q, q) * 2.0f;
                color = max(color * vig, make_float3(0.f));
                if (grain > 0.f) {
                    // Multiplicative paper grain keeps unlit pixels exactly black.
                    // Applied after outline coverage AA so it is not treated as an edge.
                    const Uint grain_seed = (pixel.x + pixel.y * res.x) ^ (frame_index * 2654435761u);
                    const Float noise = npr_rand(grain_seed) - 0.5f;
                    color = max(color * (1.f + grain * 2.f * noise), make_float3(0.f));
                }
            }

            frame_buffer().add_sample(pixel, make_float4(max(color, make_float3(0.f)), 1.f), frame_index);
        };

        outline_shader_ = device().compile(kernel, "NPR outline and post");
        outline_shader_.prewarm_compute();
    }

public:
    NprIntegrator() = default;

    explicit NprIntegrator(const IntegratorDesc &desc)
        : Integrator(desc) {
        gi_rays_ = std::clamp(desc["gi_rays"].as_int(1), 0, 4);
        gi_enabled_ = desc["gi"].as_bool(true);
        shadows_enabled_ = desc["shadows"].as_bool(true);
        outline_enabled_ = desc["outline"].as_bool(true);
        post_enabled_ = desc["post"].as_bool(true);
        taa_enabled_ = desc["taa"].as_bool(true);
        max_history_ = static_cast<uint>(std::clamp(desc["max_history"].as_int(16), 1, 64));
        lighting_scale_ = clamp_setting(desc["lighting_scale"].as_float(0.5f), 0.5f, 0.25f, 1.f);
        gi_filter_radius_ = std::clamp(desc["gi_filter_radius"].as_int(2), 0, 2);
        gi_clamp_ = clamp_setting(desc["gi_clamp"].as_float(1.0f), 1.0f, 0.05f, 8.f);
        ao_enabled_ = desc["ao"].as_bool(true);
        ao_rays_ = std::clamp(desc["ao_rays"].as_int(2), 0, 4);
        ao_strength_ = clamp_setting(desc["ao_strength"].as_float(1.0f), 1.0f, 0.f, 2.f);
        ao_distance_ = clamp_setting(desc["ao_distance"].as_float(0.35f), 0.35f, 0.005f, 10.f);
        ao_shift_ = clamp_setting(desc["ao_shift"].as_float(0.10f), 0.10f, 0.f, 0.5f);

        gi_strength_ = clamp_setting(desc["gi_strength"].as_float(0.45f), 0.45f, 0.f, 4.f);
        ambient_strength_ = clamp_setting(desc["ambient_strength"].as_float(0.045f), 0.045f, 0.f, 2.f);
        albedo_saturation_ = clamp_setting(desc["albedo_saturation"].as_float(1.18f), 1.18f, 0.f, 3.f);
        shadow_threshold_ = clamp_setting(desc["shadow_threshold"].as_float(0.06f), 0.06f, -1.f, 1.f);
        lit_threshold_ = clamp_setting(desc["lit_threshold"].as_float(0.50f), 0.50f, -1.f, 1.f);
        if (lit_threshold_ < shadow_threshold_) std::swap(lit_threshold_, shadow_threshold_);
        band_softness_ = clamp_setting(desc["band_softness"].as_float(0.035f), 0.035f, 0.001f, 0.5f);
        band_aa_scale_ = clamp_setting(desc["band_aa_scale"].as_float(1.0f), 1.0f, 0.f, 2.f);
        shade_bias_ = clamp_setting(desc["shade_bias"].as_float(0.0f), 0.0f, -0.5f, 0.5f);
        key_white_mix_ = clamp_setting(desc["key_white_mix"].as_float(0.22f), 0.22f, 0.f, 1.f);
        shadow_tint_ = sanitize_color(desc["shadow_tint"].as_float3(shadow_tint_), shadow_tint_);
        half_tint_ = sanitize_color(desc["half_tint"].as_float3(half_tint_), half_tint_);
        ambient_tint_ = sanitize_color(desc["ambient_tint"].as_float3(ambient_tint_), ambient_tint_);
        rim_tint_ = sanitize_color(desc["rim_tint"].as_float3(rim_tint_), rim_tint_);
        rim_strength_ = clamp_setting(desc["rim_strength"].as_float(0.30f), 0.30f, 0.f, 4.f);
        rim_max_width_ = clamp_setting(desc["rim_max_width"].as_float(4.0f), 4.0f, 0.f, 32.f);
        rim_threshold_ = clamp_setting(desc["rim_threshold"].as_float(0.02f), 0.02f, 0.f, 10.f);
        rim_fade_ = clamp_setting(desc["rim_fade"].as_float(0.10f), 0.10f, 0.001f, 10.f);
        rim_fresnel_inner_ = clamp_setting(desc["rim_fresnel_inner"].as_float(0.58f), 0.58f, 0.f, 1.f);
        rim_fresnel_outer_ = clamp_setting(desc["rim_fresnel_outer"].as_float(0.74f), 0.74f, 0.001f, 1.f);
        if (rim_fresnel_outer_ <= rim_fresnel_inner_) rim_fresnel_outer_ = rim_fresnel_inner_ + 0.01f;
        rim_backlight_ = clamp_setting(desc["rim_backlight"].as_float(0.25f), 0.25f, 0.f, 2.f);
        spec_strength_ = clamp_setting(desc["spec_strength"].as_float(0.55f), 0.55f, 0.f, 4.f);
        spec_power_ = clamp_setting(desc["spec_power"].as_float(32.f), 32.f, 2.f, 512.f);
        spec_threshold_ = clamp_setting(desc["spec_threshold"].as_float(0.45f), 0.45f, 0.01f, 1.f);
        virtual_key_direction_ = desc["virtual_key_direction"].as_float3(virtual_key_direction_);
        if (all(virtual_key_direction_ == make_float3(0.f))) virtual_key_direction_ = make_float3(0.45f, 0.82f, 0.35f);

        outline_width_ = clamp_setting(desc["outline_width"].as_float(1.0f), 1.0f, 0.f, 8.f);
        outline_strength_ = clamp_setting(desc["outline_strength"].as_float(0.82f), 0.82f, 0.f, 1.f);
        outline_normal_threshold_ = clamp_setting(desc["outline_normal_threshold"].as_float(0.30f), 0.30f, 0.f, 2.f);
        outline_depth_threshold_ = clamp_setting(desc["outline_depth_threshold"].as_float(0.01f), 0.01f, 0.001f, 1.f);
        ink_color_ = sanitize_color(desc["ink_color"].as_float3(ink_color_), ink_color_);

        sky_exposure_ = clamp_setting(desc["sky_exposure"].as_float(0.70f), 0.70f, 0.f, 8.f);
        sky_strength_ = clamp_setting(desc["sky_strength"].as_float(1.0f), 1.0f, 0.f, 4.f);
        sky_gradient_mix_ = clamp_setting(desc["sky_gradient_mix"].as_float(0.82f), 0.82f, 0.f, 1.f);
        sun_glow_ = clamp_setting(desc["sun_glow"].as_float(0.8f), 0.8f, 0.f, 4.f);
        sky_top_ = sanitize_color(desc["sky_top"].as_float3(sky_top_), sky_top_);
        sky_horizon_ = sanitize_color(desc["sky_horizon"].as_float3(sky_horizon_), sky_horizon_);
        sky_ground_ = sanitize_color(desc["sky_ground"].as_float3(sky_ground_), sky_ground_);

        vignette_ = clamp_setting(desc["vignette"].as_float(0.16f), 0.16f, 0.f, 1.f);
        grain_ = clamp_setting(desc["grain"].as_float(0.012f), 0.012f, 0.f, 0.2f);
        fog_density_ = clamp_setting(desc["fog_density"].as_float(0.f), 0.f, 0.f, 10.f);
        emission_strength_ = clamp_setting(desc["emission_strength"].as_float(1.0f), 1.0f, 0.f, 8.f);
        emission_exposure_ = clamp_setting(desc["emission_exposure"].as_float(1.0f), 1.0f, 0.01f, 8.f);
    }

    VS_MAKE_PLUGIN_NAME_FUNC

    void prepare() noexcept override {
        ocarina::switch_profile::Scope profile{"NPR.prepare", "buffers"};
        register_screen_buffers();
        // GBufferParam / compute_GBuffer consume these shared buffers.
        frame_buffer().prepare_visibility_buffer();
        frame_buffer().prepare_motion_vectors();
        frame_buffer().prepare_motion_depth();
        ensure_lighting_buffers();
    }

    void update_resolution(uint2 res) noexcept override {
        (void)res;
        history_state_ = {};
        lighting_history_ = {};
        taa_history_ = {};
        ensure_lighting_buffers();
    }

    void invalidation() const noexcept override {
        Integrator::invalidation();
        history_state_ = {};
        lighting_history_ = {};
        taa_history_ = {};
    }

    // The stylized pass evaluates its own shading kernels; the generic path
    // integrator virtual is unused.
    Float3 Li(RayState, Float, SampledSpectrum, const HitContext &, const RenderEnv &) const noexcept override {
        return make_float3(0.f);
    }

    [[nodiscard]] bool jitter_primary_samples() const noexcept override { return taa_active(); }
    [[nodiscard]] bool has_denoiser() const noexcept override { return false; }
    [[nodiscard]] const char *render_incompatibility() const noexcept override { return nullptr; }
    [[nodiscard]] bool allows_path_tracing_fallback() const noexcept override { return false; }

    void compile() noexcept override {
        ocarina::switch_profile::Scope profile{"NPR.compile", "compile"};
        history_state_ = {};
        lighting_history_ = {};
        taa_history_ = {};
        key_light_index_ = InvalidUI32;
        TLightSampler &light_sampler = renderer().light_sampler();
        light_sampler->for_each([&](TLight light, uint index) {
            if (key_light_index_ == InvalidUI32 && light->match(LightType::DeltaDirection)) {
                key_light_index_ = index;
            }
        });
        has_directional_key_ = key_light_index_ != InvalidUI32;
        // A directional light is also an Infinite Environment subclass; it is
        // the sun/key light, not a background environment. Only a non-delta
        // environment (spherical/HDR sky) counts as environment illumination.
        const Environment *env_light = light_sampler->env_light();
        has_env_light_ = env_light != nullptr && !env_light->match(LightType::DeltaDirection);
        update_instance_albedo_table();
        update_instance_npr_table();
        OC_INFO_FORMAT("NPR compile: gi_rays={}, ao_rays={}, shadows={}, outline={}, taa={}, history={}, lighting_scale={}, filter_radius={}, gi_clamp={}, key_light={}, env={}",
                       gi_enabled_ ? gi_rays_ : 0, ao_enabled_ ? ao_rays_ : 0, shadows_enabled_, outline_enabled_,
                       taa_active(), max_history_, lighting_scale_, gi_filter_radius_, gi_clamp_,
                       has_directional_key_ ? key_light_index_ : InvalidUI32, has_env_light_);
        compile_guide();
        compile_lighting();
        compile_lighting_resolve();
        compile_composite();
        compile_outline_mask();
        compile_outline();
    }

    void render() const noexcept override {
        const Pipeline *rp = pipeline();
        Stream &stream = rp->stream();
        reset_gpu_timing();
        auto submit = stage_submitter(stream);
        const uint2 res = frame_buffer().resolution();
        const uint2 low_res = lighting_res_;
        auto param = frame_buffer().gbuffer_param(frame_index_);
        const auto &camera = scene().sensor();
        const bool lighting_history_valid =
            max_history_ > 1u && param.motion_history_valid != 0u &&
            lighting_history_.frame != InvalidUI32 &&
            lighting_history_.frame + 1u == frame_index_ &&
            lighting_history_.projection_revision == camera->external_projection_revision() &&
            lighting_history_.fov == camera->fov_y() &&
            all(lighting_history_.full_res == res) &&
            all(lighting_history_.low_res == low_res);
        const uint lighting_length = lighting_history_valid
                                        ? std::min(lighting_history_.length + 1u, max_history_)
                                        : 1u;
        const float lighting_blend = 1.f / static_cast<float>(lighting_length);
        lighting_history_ = {frame_index_, lighting_length, camera->external_projection_revision(),
                             camera->fov_y(), res, low_res};

        const bool taa = taa_active();
        uint taa_cur_slot = 0u;
        uint taa_prev_slot = 0u;
        float taa_weight = 1.f;
        if (taa) {
            // Dynamic transforms/skinning update visibility_revision every
            // frame; their motion is handled by the motion-vector buffer, so
            // only topology/projection changes invalidate TAA history here.
            const bool taa_history_valid =
                param.motion_history_valid != 0u &&
                taa_history_.frame != InvalidUI32 &&
                taa_history_.frame + 1u == frame_index_ &&
                taa_history_.projection_revision == camera->external_projection_revision() &&
                taa_history_.fov == camera->fov_y() &&
                all(taa_history_.res == res);
            taa_prev_slot = taa_history_.parity;
            taa_cur_slot = taa_history_valid ? (taa_prev_slot ^ 1u) : 0u;
            const uint taa_length = taa_history_valid
                                        ? std::min(taa_history_.length + 1u, max_history_)
                                        : 1u;
            taa_weight = 1.f / static_cast<float>(taa_length);
            taa_history_ = {frame_index_, taa_length,
                            camera->external_projection_revision(), camera->fov_y(), res,
                            taa_cur_slot};
        }
        const float history_weight = taa ? 0.f : update_history_weight();
        const uint slot = lighting_parity_ & 1u;
        const uint previous_slot = slot ^ 1u;

        // Primary visibility: reuse the shared G-buffer and ray buffer.
        submit(frame_buffer().compute_GBuffer(param), &IntegratorStageProfile::gbuffer_ms);
        // Full-resolution normal/depth/instance guides for AA, rim and outline.
        submit(guide_shader_(param).dispatch(res), &IntegratorStageProfile::gbuffer_ms);
        // Half-resolution one-bounce GI + short-range AO tracing.
        submit(lighting_shader_(param, res, low_res).dispatch(low_res), &IntegratorStageProfile::path_tracing_ms);
        // Spatial+temporal GI/AO resolve at half resolution.
        submit(lighting_resolve_shader_(
                   param, res, low_res,
                   lighting_resolved_[slot]->view(), lighting_resolved_[previous_slot]->view(),
                   lighting_guide_history_[slot]->view(), lighting_guide_history_[previous_slot]->view(),
                   lighting_ids_history_[slot]->view(), lighting_ids_history_[previous_slot]->view(),
                   lighting_blend).dispatch(low_res),
               &IntegratorStageProfile::path_tracing_ms);
        // Full-resolution material/direct shading, full-res cast shadow and
        // bilateral GI/AO upsampling.
        submit(composite_shader_(param, history_weight, res, low_res,
                                 lighting_resolved_[slot]->view()).dispatch(res),
               &IntegratorStageProfile::path_tracing_ms);
        lighting_parity_ = previous_slot;
        // ThinOutline-style silhouette/crease measures, coverage AA ink and
        // vignette/grain.
        if (outline_enabled_) {
            submit(outline_mask_shader_(param, res).dispatch(res), &IntegratorStageProfile::postprocess_ms);
        }
        submit(outline_shader_(param, frame_index_, res,
                               history_[taa_cur_slot]->view(),
                               history_[taa_prev_slot]->view(),
                               taa_weight).dispatch(res),
               &IntegratorStageProfile::postprocess_ms);
        // Shared tone mapping / gamma presentation.
        submit(frame_buffer().render_final(frame_index_), &IntegratorStageProfile::render_final_ms);
        increase_frame_index();
    }
};

}  // namespace vision

VS_MAKE_CLASS_CREATOR(vision::NprIntegrator)
