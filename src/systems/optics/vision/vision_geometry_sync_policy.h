#pragma once

#include <chrono>
#include <cstdint>
#include <optional>

namespace Corona::Systems::Vision {

// Coalesce bursts of edits without requiring moving/animated geometry to stop.
// A quiet revision rebuilds after three stable frames; a continuous burst is
// delayed until the ceiling expires so a full-scene rebuild never interrupts
// a blocking edit sequence.
struct VisionGeometrySyncDebounce {
    using Clock = std::chrono::steady_clock;
    std::optional<Clock::time_point> first_dirty;
    std::uint32_t stable_frames{};
    static constexpr std::chrono::milliseconds kBurstCeiling{30000};

    void reset() noexcept {
        first_dirty.reset();
        stable_frames = 0;
    }

    [[nodiscard]] bool poll(bool revision_changed, Clock::time_point now) noexcept {
        if (!first_dirty) first_dirty = now;
        stable_frames = revision_changed ? 0u : stable_frames + 1u;
        if (stable_frames >= 3u) return true;                 // quiet: rebuild the settled scene
        return now - *first_dirty >= kBurstCeiling;           // burst: only the ceiling may fire
    }
};

}  // namespace Corona::Systems::Vision
