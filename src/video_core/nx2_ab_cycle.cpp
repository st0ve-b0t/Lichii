// SPDX-FileCopyrightText: Copyright 2026 Eden Emulator Project
// SPDX-License-Identifier: GPL-3.0-or-later

#include "video_core/nx2_ab_cycle.h"

#include <algorithm>
#include <cmath>
#include <limits>
#include <numeric>
#include <utility>

#include <fmt/format.h>

namespace VideoCommon::AbCycle {

namespace {

constexpr std::string_view Prefix = "EDEN_NX2_";
/// A scene this far off in draws a frame is another one: the cycle waits until it is steady again.
constexpr double SceneTolerance = 0.15;
/// Slices of the same scene are left out from here on, or beyond the usual spread if that is more.
constexpr double DrawTolerance = 0.04;
/// The back is up to this many frames ahead of the present that ends a frame, or not at all, so a
/// slice may miss their draws or have them too many.
constexpr double FramesAhead = 2.0;
/// A slice's draws are looked at in up to four parts of at least this many frames.
constexpr size_t PartFrames = 25;
constexpr double StretchSeconds = 2.0;
constexpr size_t SteadyStretches = 5;
constexpr double SteadySpread = 0.08;
constexpr double ReportSeconds = 60.0;
constexpr size_t MinFrames = 10;
constexpr size_t MinPairs = 6;
/// A setting with this many hitched slices, too many for chance or costly enough to undo its gain,
/// is not called faster.
constexpr size_t MinHitched = 2;
constexpr double HitchChance = 0.05;
/// When the game closes, slices that ended less than this before the last frame don't count, nor
/// any since the test was done, unless it went on for a while.
constexpr double ClosingSeconds = 15.0;
constexpr double WentOnSeconds = 60.0;

[[nodiscard]] std::string_view Trim(std::string_view text) {
    const size_t begin = text.find_first_not_of(" \t\r\n");
    if (begin == std::string_view::npos) {
        return {};
    }
    return text.substr(begin, text.find_last_not_of(" \t\r\n") - begin + 1);
}

[[nodiscard]] std::string_view ShortName(std::string_view name) {
    return name.starts_with(Prefix) ? name.substr(Prefix.size()) : name;
}

template <typename Entries>
[[nodiscard]] size_t FindName(const Entries& entries, std::string_view name) {
    const auto found = std::ranges::find_if(
        entries, [&](const auto& entry) { return ShortName(entry.name) == ShortName(name); });
    return static_cast<size_t>(found - entries.begin());
}

template <typename Function>
void ForEachPart(std::string_view text, char separator, Function&& function) {
    for (;;) {
        const size_t end = text.find(separator);
        function(Trim(text.substr(0, end)));
        if (end == std::string_view::npos) {
            return;
        }
        text.remove_prefix(end + 1);
    }
}

[[nodiscard]] double Median(std::vector<double> values) {
    if (values.empty()) {
        return 0.0;
    }
    const auto middle = values.begin() + static_cast<std::ptrdiff_t>(values.size() / 2);
    std::ranges::nth_element(values, middle);
    if (values.size() % 2 != 0) {
        return *middle;
    }
    return (*middle + *std::max_element(values.begin(), middle)) / 2.0;
}

/// The regularised incomplete beta function (Lentz's continued fraction).
[[nodiscard]] double IncompleteBeta(double a, double b, double x) {
    if (x <= 0.0) {
        return 0.0;
    }
    if (x >= 1.0) {
        return 1.0;
    }
    if (x > (a + 1.0) / (a + b + 2.0)) {
        return 1.0 - IncompleteBeta(b, a, 1.0 - x);
    }
    const double front = std::exp(std::lgamma(a + b) - std::lgamma(a) - std::lgamma(b) +
                                  a * std::log(x) + b * std::log(1.0 - x)) /
                         a;
    constexpr double tiny = 1e-300;
    double c = 1.0;
    double d = 1.0 / std::max(std::abs(1.0 - (a + b) * x / (a + 1.0)), tiny);
    double result = d;
    for (int i = 1; i < 300; ++i) {
        const auto step = [&](double numerator) {
            d = 1.0 + numerator * d;
            d = 1.0 / (std::abs(d) < tiny ? tiny : d);
            c = 1.0 + numerator / c;
            c = std::abs(c) < tiny ? tiny : c;
            result *= c * d;
            return std::abs(c * d - 1.0) < 1e-13;
        };
        step(i * (b - i) * x / ((a + 2.0 * i - 1.0) * (a + 2.0 * i)));
        if (step(-(a + i) * (a + b + i) * x / ((a + 2.0 * i) * (a + 2.0 * i + 1.0)))) {
            break;
        }
    }
    return front * result;
}

[[nodiscard]] double EnvNumber(const char* name, double fallback, double low, double high) {
    const char* const value = std::getenv(name);
    if (value == nullptr) {
        return fallback;
    }
    char* end{};
    const double number = std::strtod(value, &end);
    return end != value && std::isfinite(number) ? std::clamp(number, low, high) : fallback;
}

/// The chance of `count` or more of `total` when each comes with chance `each`.
[[nodiscard]] double BinomialAtLeast(size_t count, size_t total, double each) {
    return count == 0 ? 1.0
                      : IncompleteBeta(static_cast<double>(count),
                                       static_cast<double>(total - count) + 1.0, each);
}

} // Anonymous namespace

Plan ParsePlan(std::string_view text, std::span<const Switch> switches,
               std::span<const LaunchOnly> launch_only, u32 base) {
    Plan plan{.launch = base};
    plan.configurations.push_back({base == 0 ? "off" : "baseline", base});
    ForEachPart(text, ',', [&](std::string_view part) {
        if (part.empty()) {
            return;
        }
        Configuration configuration{.name = std::string{part}, .on = base};
        if (const size_t colon = part.find(':'); colon != std::string_view::npos) {
            configuration.name = Trim(part.substr(0, colon));
            part.remove_prefix(colon + 1);
        }
        bool usable = true;
        ForEachPart(part, '+', [&](std::string_view name) {
            const size_t index = FindName(switches, name);
            if (index < switches.size()) {
                configuration.on |= 1U << index;
                return;
            }
            usable = false;
            const size_t fixed = FindName(launch_only, name);
            plan.notes.push_back(fixed < launch_only.size()
                                     ? fmt::format("\"{}\" left out: {} can't change while the "
                                                   "game runs ({})",
                                                   configuration.name, name,
                                                   launch_only[fixed].reason)
                                     : fmt::format("\"{}\" left out: no switch \"{}\"",
                                                   configuration.name, name));
        });
        if (!usable) {
            return;
        }
        for (size_t index = 0; index < switches.size(); ++index) {
            const char* const needs = switches[index].needs;
            if (((configuration.on >> index) & 1) == 0 || needs == nullptr) {
                continue;
            }
            const u32 bit = 1U << FindName(switches, needs);
            if ((configuration.on & bit) == 0) {
                configuration.on |= bit;
                plan.notes.push_back(fmt::format("\"{}\" also turns on {}, which {} needs",
                                                 configuration.name, ShortName(needs),
                                                 ShortName(switches[index].name)));
            }
        }
        if (configuration.name == "base") {
            if (plan.configurations.size() > 1) {
                plan.notes.push_back("\"base\" left out: it has to come first");
                return;
            }
            base = configuration.on;
            plan.configurations.front() = {"baseline", base};
            return;
        }
        const auto same = std::ranges::find(plan.configurations, configuration.on,
                                            &Configuration::on);
        if (same != plan.configurations.end()) {
            plan.notes.push_back(
                fmt::format("\"{}\" left out: the same as \"{}\"", configuration.name, same->name));
            return;
        }
        plan.configurations.push_back(std::move(configuration));
    });
    return plan;
}

Schedule::Schedule(size_t configurations_) : configurations{configurations_} {}

u64 Schedule::Random() {
    state ^= state << 13;
    state ^= state >> 7;
    state ^= state << 17;
    return state;
}

size_t Schedule::Next() {
    if (since_baseline >= 2 || configurations < 2) {
        since_baseline = 0;
        return 0;
    }
    ++since_baseline;
    second_try = !again.empty();
    if (second_try) {
        const size_t next = again.back();
        again.pop_back();
        return next;
    }
    if (round.empty()) {
        round.resize(configurations - 1);
        std::iota(round.begin(), round.end(), size_t{1});
        for (size_t left = round.size(); left > 1; --left) {
            std::swap(round[left - 1], round[Random() % left]);
        }
    }
    const size_t next = round.back();
    round.pop_back();
    return next;
}

void Schedule::Again(size_t configuration) {
    if (configuration != 0 && !second_try) {
        again.push_back(configuration);
    }
    since_baseline = 2;
}

double Schedule::Length() {
    return 0.75 + 0.5 * static_cast<double>(Random() >> 11) / 9007199254740992.0;
}

double Slice::MeanMs() const {
    return frame_ms.empty() ? 0.0
                            : std::accumulate(frame_ms.begin(), frame_ms.end(), 0.0) /
                                  static_cast<double>(frame_ms.size());
}

void CheckSlice(Slice& slice, std::span<const double> part_draws) {
    if (slice.frame_ms.size() < MinFrames) {
        slice.spoiled = Spoiled::Short;
        return;
    }
    if (std::ranges::any_of(part_draws, [&](double draws) {
            return std::abs(draws - slice.draws) > SceneTolerance * slice.draws;
        })) {
        slice.spoiled = Spoiled::Scene;
        return;
    }
    const double median = Median({slice.frame_ms.begin(), slice.frame_ms.end()});
    for (const float ms : slice.frame_ms) {
        if (ms > std::max(100.0, 4.0 * median)) {
            slice.spoiled = Spoiled::Hitch;
            slice.hitch_ms += ms - median;
        }
    }
}

void CheckScenes(std::span<Slice> slices) {
    std::vector<double> values;
    for (const Slice& slice : slices) {
        if (slice.spoiled == Spoiled::No) {
            values.push_back(slice.draws);
        }
    }
    const double median = Median(values);
    for (double& value : values) {
        value = std::abs(value - median);
    }
    const double usual = 5.0 * 1.4826 * Median(values);
    for (Slice& slice : slices) {
        const double ahead =
            FramesAhead / static_cast<double>(std::max<size_t>(slice.frame_ms.size(), 1));
        const double limit =
            std::clamp(usual, std::clamp(ahead, DrawTolerance, SceneTolerance) * median,
                       SceneTolerance * median);
        if ((slice.spoiled == Spoiled::No || slice.spoiled == Spoiled::Hitch) &&
            std::abs(slice.draws - median) > limit) {
            slice.spoiled = Spoiled::Scene;
        }
    }
}

double StudentP(double t, double degrees) {
    return IncompleteBeta(degrees / 2.0, 0.5, degrees / (degrees + t * t));
}

double StudentT(double p, double degrees) {
    double low = 0.0;
    double high = 1.0;
    while (StudentP(high, degrees) > p && high < 1e9) {
        high *= 2.0;
    }
    for (int i = 0; i < 100; ++i) {
        const double middle = (low + high) / 2.0;
        (StudentP(middle, degrees) > p ? low : high) = middle;
    }
    return high;
}

Difference TrimmedDifference(std::span<const double> differences, double shared) {
    Difference result{.pairs = differences.size()};
    if (differences.empty()) {
        return result;
    }
    std::vector<double> sorted{differences.begin(), differences.end()};
    std::ranges::sort(sorted);
    const double count = static_cast<double>(sorted.size());
    result.plain = std::accumulate(sorted.begin(), sorted.end(), 0.0) / count;
    const size_t cut = sorted.size() / 5;
    const double kept = static_cast<double>(sorted.size() - 2 * cut);
    const auto begin = sorted.begin() + static_cast<std::ptrdiff_t>(cut);
    const auto end = sorted.end() - static_cast<std::ptrdiff_t>(cut);
    result.mean = std::accumulate(begin, end, 0.0) / kept;
    if (sorted.size() < 2) {
        result.half95 = std::numeric_limits<double>::infinity();
        return result;
    }
    std::fill(sorted.begin(), begin, *begin);
    std::fill(end, sorted.end(), *(end - 1));
    const double middle = std::accumulate(sorted.begin(), sorted.end(), 0.0) / count;
    double squares = 0.0;
    for (const double value : sorted) {
        squares += (value - middle) * (value - middle);
    }
    const double error =
        std::sqrt(squares / (count - 1.0) * count * shared) / kept;
    const double degrees = std::max((kept - 1.0) / shared, 1.0);
    result.half95 = error * StudentT(0.05, degrees);
    result.p = error > 0.0 ? StudentP(result.mean / error, degrees)
                           : (result.mean != 0.0 ? 0.0 : 1.0);
    return result;
}

std::vector<Result> Analyse(std::span<const Slice> slices, size_t configurations, double reach) {
    /// The slices of a configuration between the same two baseline slices.
    struct Pair {
        std::array<const Slice*, 2> baselines{};
        std::array<double, 2> weights{}; ///< sums, as below
        double frame{};
        double busy{};
        double slices{};
    };
    std::vector<Result> results(configurations);
    std::vector<std::vector<float>> frames(configurations);
    std::vector<std::vector<Pair>> pairs(configurations);
    std::vector<size_t> hitch_frames(configurations);
    const auto middle = [](const Slice& slice) { return (slice.start + slice.end) / 2.0; };
    const auto baseline_near = [&](size_t from, std::ptrdiff_t step) -> const Slice* {
        for (std::ptrdiff_t at = static_cast<std::ptrdiff_t>(from) + step;
             at >= 0 && at < static_cast<std::ptrdiff_t>(slices.size()); at += step) {
            const Slice& slice = slices[static_cast<size_t>(at)];
            if (std::abs(middle(slice) - middle(slices[from])) > reach) {
                return nullptr;
            }
            if (slice.configuration == 0 && slice.spoiled == Spoiled::No) {
                return &slice;
            }
        }
        return nullptr;
    };
    for (size_t index = 0; index < slices.size(); ++index) {
        const Slice& slice = slices[index];
        Result& result = results[slice.configuration];
        if (slice.spoiled == Spoiled::No || slice.spoiled == Spoiled::Hitch) {
            result.hitch_ms += slice.hitch_ms;
            hitch_frames[slice.configuration] += slice.frame_ms.size();
        }
        if (slice.spoiled != Spoiled::No) {
            ++result.spoiled;
            result.hitched += slice.spoiled == Spoiled::Hitch ? 1 : 0;
            continue;
        }
        ++result.slices;
        result.busy_ms += slice.busy_ms;
        result.idle_ms += slice.idle_ms;
        auto& all = frames[slice.configuration];
        all.insert(all.end(), slice.frame_ms.begin(), slice.frame_ms.end());
        if (slice.configuration == 0) {
            continue;
        }
        const Slice* const before = baseline_near(index, -1);
        const Slice* const after = baseline_near(index, 1);
        if (before == nullptr || after == nullptr) {
            continue;
        }
        const double weight =
            (middle(slice) - middle(*before)) / (middle(*after) - middle(*before));
        const auto against = [&](double value, double first, double last) {
            return value - (first + (last - first) * weight);
        };
        auto& own = pairs[slice.configuration];
        const std::array baselines{before, after};
        if (own.empty() || own.back().baselines != baselines) {
            own.push_back({.baselines = baselines});
        }
        Pair& pair = own.back();
        pair.weights[0] += 1.0 - weight;
        pair.weights[1] += weight;
        pair.frame += against(slice.MeanMs(), before->MeanMs(), after->MeanMs());
        pair.busy += against(slice.busy_ms, before->busy_ms, after->busy_ms);
        pair.slices += 1.0;
    }
    const size_t baseline_slices = results[0].slices + results[0].hitched;
    for (size_t index = 0; index < configurations; ++index) {
        Result& result = results[index];
        if (result.slices != 0) {
            result.busy_ms /= static_cast<double>(result.slices);
            result.idle_ms /= static_cast<double>(result.slices);
        }
        result.hitch_ms /= static_cast<double>(std::max<size_t>(hitch_frames[index], 1));
        const size_t own_slices = result.slices + result.hitched;
        if (index != 0 && own_slices + baseline_slices != 0) {
            // Were they alike, each hitched slice would be one of the setting's this often.
            result.hitch_p = BinomialAtLeast(result.hitched, result.hitched + results[0].hitched,
                                             static_cast<double>(own_slices) /
                                                 static_cast<double>(own_slices + baseline_slices));
        }
        auto& all = frames[index];
        if (!all.empty()) {
            std::ranges::sort(all);
            result.mean_ms = std::accumulate(all.begin(), all.end(), 0.0) /
                             static_cast<double>(all.size());
            const auto percentile = [&](size_t percent) {
                return static_cast<double>(all[(all.size() - 1) * percent / 100]);
            };
            result.p50_ms = percentile(50);
            result.p95_ms = percentile(95);
            result.p99_ms = percentile(99);
        }
        auto& own = pairs[index];
        if (own.empty()) {
            continue;
        }
        std::vector<double> frame;
        std::vector<double> busy;
        // Pairs next to each other share a baseline slice, so they err alike: with slices of equal
        // spread, by the product of its weights.
        double variance = 0.0;
        double covariance = 0.0;
        for (size_t at = 0; at < own.size(); ++at) {
            Pair& pair = own[at];
            frame.push_back(pair.frame / pair.slices);
            busy.push_back(pair.busy / pair.slices);
            pair.weights[0] /= pair.slices;
            pair.weights[1] /= pair.slices;
            variance += 1.0 / pair.slices + pair.weights[0] * pair.weights[0] +
                        pair.weights[1] * pair.weights[1];
            for (size_t other = 0; other < at; ++other) {
                for (size_t a = 0; a < 2; ++a) {
                    for (size_t b = 0; b < 2; ++b) {
                        covariance += pair.baselines[a] == own[other].baselines[b]
                                          ? 2.0 * pair.weights[a] * own[other].weights[b]
                                          : 0.0;
                    }
                }
            }
        }
        const double shared = 1.0 + covariance / variance;
        result.frame = TrimmedDifference(frame, shared);
        result.busy = TrimmedDifference(busy, shared);
    }
    return results;
}

std::vector<std::string> Table(std::span<const Configuration> configurations,
                               std::span<const Result> results, std::span<const Slice> slices,
                               bool final) {
    std::vector<std::string> lines;
    const auto left_out = [&](Spoiled why) {
        return std::ranges::count(slices, why, &Slice::spoiled);
    };
    const auto good = left_out(Spoiled::No);
    const auto all = static_cast<std::ptrdiff_t>(slices.size());
    lines.push_back(fmt::format(
        "{} of {} slices count. Left out: {} the view changed, {} a hitch (loading), {} too short",
        good, all, left_out(Spoiled::Scene), left_out(Spoiled::Hitch), left_out(Spoiled::Short)));
    if (good * 2 < all) {
        lines.push_back("WARNING: more than half of the slices were left out, so don't trust this "
                        "much");
    }
    size_t width = 7;
    for (const Configuration& configuration : configurations) {
        width = std::max(width, configuration.name.size());
    }
    lines.push_back(fmt::format("{:<{}} |  fps | frame ms: mean  p50   p95   p99 | GPUBack ms: "
                                "busy  idle | slices | hitches | fps change (95% range)     | GPUBack busy "
                                "change | verdict",
                                "setting", width));
    const double base_ms = results[0].mean_ms;
    // With several configurations one of them looks good by chance more often: "faster" takes
    // that into account, "probably" doesn't.
    const double strict = 0.05 / static_cast<double>(std::max<size_t>(results.size() - 1, 1));
    for (size_t index = 0; index < results.size(); ++index) {
        const Result& result = results[index];
        std::string line = fmt::format("{:<{}} |", configurations[index].name, width);
        if (result.slices == 0) {
            lines.push_back(line + " no data yet");
            continue;
        }
        line += fmt::format(" {:4.1f} |           {:5.2f} {:5.2f} {:5.2f} {:5.2f} |             "
                            "{:5.2f} {:5.2f} | {:6} | {:7} |",
                            1000.0 / result.mean_ms, result.mean_ms, result.p50_ms, result.p95_ms,
                            result.p99_ms, result.busy_ms, result.idle_ms, result.slices, result.hitched);
        const bool hitches = result.hitched >= MinHitched && result.hitch_p < HitchChance;
        constexpr const char* stuttered = ", and it stuttered more than without it";
        if (index == 0) {
            line += fmt::format(" {:<26} | {:<19} | compared with", "", "");
        } else if (!result.frame || result.frame->pairs < MinPairs || base_ms <= 0.0) {
            line += fmt::format(" {:<26} | {:<19} | too early to tell{}", "", "",
                                final && hitches ? stuttered : "");
        } else {
            const Difference& frame = *result.frame;
            const auto fps_percent = [&](double ms) {
                return 100.0 * (base_ms / std::max(base_ms + ms, 0.001) - 1.0);
            };
            const bool strictly = frame.p < strict;
            const bool probably = frame.p < 0.05;
            const bool undone = result.hitched >= MinHitched &&
                                result.hitch_ms - results[0].hitch_ms > -frame.mean;
            std::string verdict = "no clear difference";
            if (!final) {
                verdict = "measuring, no verdict yet";
            } else if (probably && frame.mean < 0.0 && (hitches || undone)) {
                verdict = "NOT called faster: it stuttered more than without it";
            } else if (probably && frame.mean < 0.0 && frame.plain >= 0.0) {
                verdict = "NOT called faster: its slow moments cost what it gains";
            } else {
                if (probably) {
                    verdict = frame.mean < 0.0 ? (strictly ? "FASTER" : "probably faster")
                                               : (strictly ? "SLOWER" : "probably slower");
                }
                if (hitches) {
                    verdict += stuttered;
                } else if (probably && frame.mean < 0.0 && result.hitch_ms > results[0].hitch_ms) {
                    // Too few to say more, and a rare long stall can cost more than was gained.
                    verdict += ", but it also stuttered: test it for longer";
                }
            }
            line += fmt::format(
                " {:<26} | {:<19} | {}",
                fmt::format("{:+.1f}% ({:+.1f}% to {:+.1f}%)", fps_percent(frame.mean),
                            fps_percent(frame.mean + frame.half95),
                            fps_percent(frame.mean - frame.half95)),
                fmt::format("{:+.2f} ms +/- {:.2f}", result.busy->mean, result.busy->half95),
                verdict);
        }
        lines.push_back(std::move(line));
    }
    return lines;
}

Options ReadOptions() {
    Options options;
    options.delay = EnvNumber("EDEN_NX2_AB_CYCLE_DELAY", options.delay, 0.0, 3600.0);
    options.slice = EnvNumber("EDEN_NX2_AB_CYCLE_SLICE", options.slice, 1.5, 60.0);
    options.minutes = EnvNumber("EDEN_NX2_AB_CYCLE_MINUTES", options.minutes, 0.5, 600.0);
    options.min_draws = EnvNumber("EDEN_NX2_AB_CYCLE_MIN_DRAWS", options.min_draws, 0.0, 1e6);
    return options;
}

Cycle::Cycle(Plan plan_, std::span<const Switch> switches_, const Options& options_,
             std::function<void(const std::string&)> log_, Placement (*placement_)())
    : plan{std::move(plan_)}, switches{switches_}, options{options_}, log{std::move(log_)},
      schedule{plan.configurations.size()}, work(plan.configurations.size()),
      placement{placement_}, placements(plan.configurations.size()) {
    for (const std::string& note : plan.notes) {
        log(note);
    }
    for (const Configuration& configuration : plan.configurations) {
        std::string names;
        for (size_t index = 0; index < switches.size(); ++index) {
            if (((configuration.on >> index) & 1) != 0) {
                names += fmt::format("{}{}", names.empty() ? "" : " + ",
                                     ShortName(switches[index].name));
            }
        }
        log(fmt::format("setting \"{}\": {}", configuration.name,
                        names.empty() ? "every switch off" : names));
    }
    log(fmt::format("WAITING for {:.0f} s, then until the picture is steady: go to the test spot "
                    "and stand still",
                    options.delay));
}

Cycle::~Cycle() {
    for (size_t index = 0; index < switches.size(); ++index) {
        switches[index].get().Set(((plan.launch >> index) & 1) != 0);
    }
}

double Cycle::Seconds(u64 ns) const {
    return static_cast<double>(ns - first_ns) / 1e9;
}

std::optional<u32> Cycle::Frame(const Sample& sample) {
    if (first_ns == 0) {
        first_ns = sample.present_ns;
    }
    ++frames;
    last_ns = sample.present_ns;
    if (state == State::Waiting) {
        if (plan.configurations.size() < 2 || Seconds(sample.present_ns) < options.delay ||
            !Steady(sample)) {
            return std::nullopt;
        }
        const double draws =
            std::accumulate(stretches.begin(), stretches.end(), 0.0) / SteadyStretches;
        if (!slices.empty() && std::abs(draws - scene_draws) > SceneTolerance * scene_draws) {
            Report("RESULTS of the place before", true);
            log("This is another place: starting over");
            slices.clear();
            work.assign(work.size(), {});
            placements.assign(placements.size(), {});
            measured = reported = 0.0;
            done = false;
            logged_slices = 0;
        }
        if (slices.empty()) {
            scene_draws = draws;
        }
        state = State::Running;
        log(fmt::format("STARTED at {:.0f} draws a frame: stand still and leave the camera alone "
                        "for {:.0f} minutes",
                        draws, std::max(1.0, std::ceil(options.minutes - measured / 60.0))));
        return Begin(schedule.Next(), sample);
    }
    const double into = static_cast<double>(sample.present_ns - slice_start_ns) / 1e9;
    if (!measuring) {
        if (into >= options.warmup) {
            measuring = true;
            samples.assign(1, sample);
            placement_start = placement != nullptr ? placement() : Placement{};
        }
        return std::nullopt;
    }
    samples.push_back(sample);
    if (into < slice_seconds) {
        return std::nullopt;
    }
    const bool same_scene = EndSlice();
    const size_t ended = configuration;
    if (slices.back().spoiled != Spoiled::No) {
        schedule.Again(ended);
    }
    if (!same_scene) {
        log("PAUSED: the picture changed. Go back to the spot and stand still");
        state = State::Waiting;
        stretches.clear();
        stretch_start = {};
        configuration = 0;
        return plan.configurations[0].on;
    }
    measured += into;
    if (!done && measured >= options.minutes * 60.0) {
        done = true;
        done_at = Seconds(sample.present_ns);
        reported = measured;
        Report("FINISHED, final RESULTS", true);
        log("You can close the game now. It keeps measuring until then");
    } else if (measured - reported >= ReportSeconds) {
        reported = measured;
        Report("RESULTS so far", false);
    }
    return Begin(schedule.Next(), sample);
}

bool Cycle::Steady(const Sample& sample) {
    if (stretch_start.present_ns == 0) {
        stretch_start = sample;
        stretch_frames = 0;
        return false;
    }
    ++stretch_frames;
    if (static_cast<double>(sample.present_ns - stretch_start.present_ns) < StretchSeconds * 1e9) {
        return false;
    }
    stretches.push_back(static_cast<double>(sample.draws - stretch_start.draws) / stretch_frames);
    stretch_start = sample;
    stretch_frames = 0;
    if (stretches.size() > SteadyStretches) {
        stretches.pop_front();
    }
    const auto [low, high] = std::ranges::minmax(stretches);
    return stretches.size() == SteadyStretches && low >= options.min_draws &&
           high - low <= SteadySpread * low;
}

bool Cycle::EndSlice() {
    if (placement != nullptr) {
        const Placement end = placement();
        Placement& own = placements[configuration];
        own.checks += end.checks - placement_start.checks;
        own.off += end.off - placement_start.off;
        own.running += end.running - placement_start.running;
        own.shared += end.shared - placement_start.shared;
    }
    const Sample& first = samples.front();
    const Sample& last = samples.back();
    const size_t count = samples.size() - 1;
    Slice slice{
        .configuration = configuration,
        .start = Seconds(first.present_ns),
        .end = Seconds(last.present_ns),
        .draws = static_cast<double>(last.draws - first.draws) / static_cast<double>(count),
    };
    slice.frame_ms.reserve(count);
    for (size_t index = 1; index < samples.size(); ++index) {
        slice.frame_ms.push_back(static_cast<float>(
            static_cast<double>(samples[index].present_ns - samples[index - 1].present_ns) / 1e6));
    }
    const double idle = static_cast<double>(last.idle_ticks - first.idle_ticks) /
                        static_cast<double>(std::max<u64>(last.ticks - first.ticks, 1));
    slice.idle_ms = idle * slice.MeanMs();
    slice.busy_ms = slice.MeanMs() - slice.idle_ms;
    std::array<double, 4> parts{};
    const size_t num_parts = std::min(count / PartFrames, parts.size());
    for (size_t part = 0; part < num_parts; ++part) {
        const size_t begin = count * part / num_parts;
        const size_t end = count * (part + 1) / num_parts;
        parts[part] = static_cast<double>(samples[end].draws - samples[begin].draws) /
                      static_cast<double>(end - begin);
    }
    CheckSlice(slice, std::span{parts}.first(num_parts));
    if (slice.spoiled != Spoiled::Short &&
        std::abs(slice.draws - scene_draws) > SceneTolerance * scene_draws) {
        slice.spoiled = Spoiled::Scene;
    }
    const bool same_scene = slice.spoiled != Spoiled::Scene;
    slices.push_back(std::move(slice));
    return same_scene;
}

u32 Cycle::Begin(size_t configuration_, const Sample& sample) {
    configuration = configuration_;
    slice_start_ns = sample.present_ns;
    slice_seconds = std::max(options.slice * schedule.Length(), 2.0 * options.warmup);
    measuring = false;
    samples.clear();
    return plan.configurations[configuration].on;
}

std::vector<u64> Cycle::ReadWork() const {
    std::vector<u64> counts(switches.size());
    for (size_t index = 0; index < switches.size(); ++index) {
        counts[index] = switches[index].work != nullptr ? switches[index].work() : 0;
    }
    return counts;
}

bool Cycle::Uses(std::string_view name) const {
    const size_t index = FindName(switches, name);
    return std::ranges::any_of(plan.configurations, [index](const Configuration& configuration) {
        return ((u64{configuration.on} >> index) & 1) != 0;
    });
}

void Cycle::Flipped() {
    const std::vector<u64> counts = ReadWork();
    if (!work_start.empty()) {
        Work& ended = work[work_configuration];
        ended.done.resize(counts.size());
        ended.frames += frames - work_frames_start;
        for (size_t index = 0; index < counts.size(); ++index) {
            // The profile's report starts the counts over.
            ended.done[index] += counts[index] >= work_start[index]
                                     ? counts[index] - work_start[index]
                                     : counts[index];
        }
    }
    work_start = counts;
    work_configuration = configuration;
    work_frames_start = frames;
}

void Cycle::Close() {
    const double last = Seconds(last_ns);
    const double until =
        done && last - done_at < WentOnSeconds ? done_at : last - ClosingSeconds;
    std::erase_if(slices, [until](const Slice& slice) { return slice.end > until; });
    logged_slices = std::min(logged_slices, slices.size());
    measured = 0.0;
    for (const Slice& slice : slices) {
        measured += slice.end - slice.start + options.warmup;
    }
    Report("RESULTS at the end", true);
}

void Cycle::LogSlices() {
    std::string text;
    size_t on_line = 0;
    for (; logged_slices < slices.size(); ++logged_slices) {
        const Slice& slice = slices[logged_slices];
        text += fmt::format("{}{} {:.1f} {:.2f} {:.2f} {:.0f}{}", text.empty() ? "" : ", ",
                            plan.configurations[slice.configuration].name, slice.start,
                            slice.MeanMs(), slice.busy_ms, slice.draws,
                            slice.spoiled == Spoiled::No ? "" : " left out");
        if (++on_line == 20) {
            log("Slices (setting, second, frame ms, GPUBack busy ms, draws): " + text);
            text.clear();
            on_line = 0;
        }
    }
    if (!text.empty()) {
        log("Slices (setting, second, frame ms, GPUBack busy ms, draws): " + text);
    }
}

void Cycle::Report(std::string_view title, bool final) {
    if (slices.empty()) {
        log(fmt::format("{}: nothing measured", title));
        return;
    }
    std::vector<Slice> checked = slices;
    CheckScenes(checked);
    const auto results =
        Analyse(checked, plan.configurations.size(), 6.0 * options.slice);
    LogSlices();
    log(fmt::format("{} after {:.1f} minutes of testing:", title, measured / 60.0));
    for (const std::string& line : Table(plan.configurations, results, checked, final)) {
        log(line);
    }
    ReportWork();
    ReportPlacement();
    log("END of results");
}

void Cycle::ReportPlacement() {
    if (placement == nullptr) {
        return;
    }
    const auto percent = [](u64 part, u64 whole) {
        return whole != 0 ? fmt::format("{:.0f}%", 100.0 * static_cast<double>(part) /
                                                       static_cast<double>(whole))
                          : std::string{"?"};
    };
    std::string text;
    for (size_t index = 0; index < placements.size(); ++index) {
        const Placement& own = placements[index];
        if (own.checks != 0) {
            text += fmt::format("{}{} {} / {}", text.empty() ? "" : ", ",
                                plan.configurations[index].name, percent(own.off, own.checks),
                                percent(own.shared, own.running));
        }
    }
    log(text.empty() ? "GPUBack's core was not checked: the CPU has no pinning plan, or pinning is "
                       "off"
                     : "GPUBack not held on its own core / its core shared with another busy "
                       "emulator thread, share of checks: " +
                           text);
}

void Cycle::ReportWork() {
    std::string text;
    for (size_t index = 0; index < switches.size(); ++index) {
        if (switches[index].work == nullptr) {
            continue;
        }
        u64 count = 0;
        u64 over = 0;
        for (size_t at = 0; at < work.size(); ++at) {
            if (((plan.configurations[at].on >> index) & 1) != 0 && !work[at].done.empty()) {
                count += work[at].done[index];
                over += work[at].frames;
            }
        }
        if (over != 0) {
            text += fmt::format("{}{} {:.0f}", text.empty() ? "" : ", ",
                                ShortName(switches[index].name),
                                static_cast<double>(count) / static_cast<double>(over));
        }
    }
    if (!text.empty()) {
        log("Times a frame each switch did something while on (0: it can't help here): " + text);
    }
}

} // namespace VideoCommon::AbCycle
