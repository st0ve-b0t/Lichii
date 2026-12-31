// SPDX-FileCopyrightText: Copyright 2026 Eden Emulator Project
// SPDX-License-Identifier: GPL-3.0-or-later

#include <algorithm>
#include <array>
#include <atomic>
#include <chrono>
#include <deque>
#include <fstream>
#include <iterator>
#include <map>
#include <mutex>
#include <stop_token>
#include <thread>

#include <fmt/format.h>

#include "common/fs/path_util.h"
#include "common/logging.h"
#include "common/nx2_autopilot_state.h"
#include "common/polyfill_thread.h"
#include "common/settings.h"
#include "common/thread.h"
#include "core/core.h"
#include "core/debugger/nx2_autopilot.h"
#include "core/debugger/nx2_debug_tools.h"
#include "core/frontend/framebuffer_layout.h"
#include "hid_core/frontend/emulated_controller.h"
#include "hid_core/hid_core.h"
#include "video_core/gpu.h"
#include "video_core/renderer_base.h"

namespace Core::Autopilot {
namespace {

using namespace std::chrono_literals;
using Clock = std::chrono::steady_clock;

void Say(const std::string& line) {
    LOG_INFO(Input, "Autopilot | {}", line);
}

SaveCopy& Copy() {
    static SaveCopy copy{
        Common::FS::ToU8String(!Common::Autopilot::RecordFile().empty()
                                   ? Common::Autopilot::RecordFile()
                                   : Common::Autopilot::PlayFile()),
        !Common::Autopilot::RecordFile().empty()};
    return copy;
}
std::mutex copy_mutex;

/// A screenshot as it came from the renderer, BGRA.
struct Colours {
    std::vector<u8> bgra;
    u32 width{};
    u32 height{};
    bool invert_y{};
};
using SharedColours = std::shared_ptr<const Colours>;

/// EDEN_NX2_AUTOPILOT_FLASHES=1: counts pictures that differ from those around them, by NVN mode.
class Flashes {
public:
    static bool On() {
        static const bool on = std::getenv("EDEN_NX2_AUTOPILOT_FLASHES") != nullptr;
        return on;
    }

    void See(const Picture& picture, SharedColours colours) {
        if (!On()) {
            return;
        }
        const u32 mode = Common::Autopilot::g_nvn_mode.load(std::memory_order_relaxed);
        if (!seen.empty() && mode != seen.back().mode) {
            Report();
        }
        seen.push_back({picture, mode, g_nx2_present_count.load(std::memory_order_relaxed),
                        std::move(colours)});
        if (seen.size() < Window) {
            return;
        }
        Judge();
        seen.pop_front();
    }

    void Report() const {
        for (const auto& [mode, count] : counts) {
            Say(fmt::format("FLASHES mode {}: {} pictures judged, {} flashes", mode, count.judged,
                            count.flashes));
        }
    }

private:
    static constexpr size_t Window = 11;
    static constexpr double Still = 3.0;
    static constexpr double Flash = 5.0;
    struct Seen {
        Picture picture;
        u32 mode;
        u64 present;
        SharedColours colours;
    };
    struct Count {
        u64 judged{};
        u64 flashes{};
    };

    void Judge() {
        const Seen& middle = seen[Window / 2];
        Picture usual;
        for (size_t at = 0; at < usual.luma.size(); ++at) {
            std::array<u8, Window> values;
            for (size_t i = 0; i < Window; ++i) {
                values[i] = seen[i].picture.luma[at];
            }
            std::ranges::nth_element(values, values.begin() + Window / 2);
            usual.luma[at] = values[Window / 2];
        }
        // Only where the view stands still: most of the others have to look alike.
        const auto alike = std::ranges::count_if(
            seen, [&](const Seen& s) { return Difference(s.picture, usual) < Still; });
        if (alike < static_cast<std::ptrdiff_t>(Window) - 4) {
            return;
        }
        Count& count = counts[middle.mode];
        ++count.judged;
        if (const double away = Difference(middle.picture, usual); away > Flash) {
            ++count.flashes;
            if (++said <= 400) {
                Say(fmt::format("FLASH at present {} in mode {}: differs by {:.1f}",
                                middle.present, middle.mode, away));
            }
            if (count.flashes <= 24) {
                Save(middle);
            }
        }
    }

    /// Three pictures below each other: the one before, the flash, the one after.
    void Save(const Seen& middle) const {
        static const char* const folder = std::getenv("EDEN_NX2_AUTOPILOT_FLASH_DIR");
        if (folder == nullptr) {
            return;
        }
        std::string rgb;
        u32 width{}, height{};
        for (size_t at = Window / 2 - 1; at <= Window / 2 + 1; ++at) {
            const SharedColours& c = seen[at].colours;
            if (!c || c->bgra.size() < size_t{c->width} * c->height * 4) {
                return;
            }
            width = c->width;
            height += c->height;
            for (u32 y = 0; y < c->height; ++y) {
                const u32 row = c->invert_y ? c->height - 1 - y : y;
                const u8* pixel = c->bgra.data() + size_t{row} * c->width * 4;
                for (u32 x = 0; x < c->width; ++x, pixel += 4) {
                    rgb.push_back(static_cast<char>(pixel[2]));
                    rgb.push_back(static_cast<char>(pixel[1]));
                    rgb.push_back(static_cast<char>(pixel[0]));
                }
            }
        }
        std::ofstream file{fmt::format("{}/flash-m{}-{}.ppm", folder, middle.mode, middle.present),
                           std::ios::binary};
        file << fmt::format("P6\n{} {}\n255\n", width, height) << rgb;
    }

    std::deque<Seen> seen;
    std::map<u32, Count> counts;
    u64 said{};
};

/// Asks the renderer for small screenshots and never waits for one.
class Camera {
public:
    explicit Camera(System& system_) : system{system_} {}

    std::optional<Picture> Poll() {
        std::optional<Picture> picture;
        if (shot && shot->done.load(std::memory_order_acquire)) {
            picture = Shrink(shot->pixels, layout.width, layout.height, shot->invert_y);
            if (Flashes::On()) {
                last = std::make_shared<const Colours>(Colours{
                    std::move(shot->pixels), layout.width, layout.height, shot->invert_y});
            }
            shot.reset();
        }
        const auto now = Clock::now();
        if (!shot && now - asked >= (Flashes::On() ? 0ms : 200ms)) {
            auto& renderer = system.GPU().Renderer();
            if (!renderer.IsScreenshotPending()) {
                asked = now;
                shot = std::make_shared<Shot>();
                shot->pixels.resize(size_t{layout.width} * layout.height * 4);
                renderer.RequestScreenshot(
                    shot->pixels.data(),
                    [shot = shot](bool invert_y) {
                        shot->invert_y = invert_y;
                        shot->done.store(true, std::memory_order_release);
                    },
                    layout);
            }
        }
        return picture;
    }

    /// The whole screenshot behind the last picture, if flashes are counted.
    const SharedColours& Last() const {
        return last;
    }

private:
    SharedColours last;
    struct Shot {
        std::vector<u8> pixels;
        bool invert_y{};
        std::atomic<bool> done{};
    };
    System& system;
    const Layout::FramebufferLayout layout{Layout::DefaultFrameLayout(256, 144)};
    std::shared_ptr<Shot> shot;
    Clock::time_point asked{};
};

/// What the game reads while the autopilot plays. It outlives the thread that writes it.
struct Hands {
    std::mutex mutex;
    Input input;

    HID::InjectedInput Read() {
        std::scoped_lock lock{mutex};
        // Both sticks are always set, so a drifting one can't move the player.
        return {.buttons = static_cast<HID::NpadButton>(input.buttons),
                .left = HID::AnalogStickState{.x = input.sticks[0], .y = input.sticks[1]},
                .right = HID::AnalogStickState{.x = input.sticks[2], .y = input.sticks[3]}};
    }
};

} // Anonymous namespace

std::filesystem::path SaveDirectory(const std::filesystem::path& real, u64 program_id) {
    std::scoped_lock lock{copy_mutex};
    return Copy().Directory(real, program_id);
}

struct Service::Impl {
    Impl(System& system_, u64 program_id_) : system{system_}, program_id{program_id_} {
        thread = std::jthread{[this](std::stop_token stop) {
            Common::SetCurrentThreadName("Autopilot");
            try {
                Common::Autopilot::RecordFile().empty() ? Play(stop) : Record(stop);
            } catch (const std::exception& error) {
                Say(fmt::format("GAVE UP: {}", error.what()));
            }
            // Whoever started this closes the game now. If nobody does, it must not go on: what
            // the player does from here would be lost with the copy of the saves.
            for (int wait = 0; wait < 150 && !stop.stop_requested(); ++wait) {
                std::this_thread::sleep_for(100ms);
            }
            if (!stop.stop_requested()) {
                Say("CLOSING: this game runs on a copy of the saves, so nobody should play on");
                system.Exit();
            }
        }};
    }

    /// Player 1, or the handheld controller when that is the one in use.
    HID::EmulatedController* Controller() {
        for (const auto id : {HID::NpadIdType::Player1, HID::NpadIdType::Handheld}) {
            auto* const controller = system.HIDCore().GetEmulatedController(id);
            if (controller->IsConnected()) {
                return controller;
            }
        }
        return nullptr;
    }
    static std::string Name(const HID::EmulatedController& controller) {
        return fmt::format("{} style {}",
                           controller.GetNpadIdType() == HID::NpadIdType::Handheld ? "handheld"
                                                                                   : "player 1",
                           static_cast<u32>(controller.GetNpadStyleIndex()));
    }
    Moment Look(Camera& camera) {
        return {.now = std::chrono::duration<double>(Clock::now() - start).count(),
                .presents = g_nx2_present_count.load(std::memory_order_relaxed),
                .draws = Common::Autopilot::g_draws.load(std::memory_order_relaxed),
                .picture = camera.Poll()};
    }
    void CheckSaves() {
        std::scoped_lock lock{copy_mutex};
        if (!Copy().Error().empty()) {
            throw std::runtime_error{
                fmt::format("the saves could not be copied ({}). This game runs without a save, "
                            "and yours is untouched",
                            Copy().Error())};
        }
    }

    /// EDEN_NX2_AUTOPILOT_PICTURE=<file.png>: what the game shows where the playback ended.
    /// EDEN_NX2_AUTOPILOT_BURST=<n>: as many pictures one after the other, <file.png>.00.png on.
    void SavePictures(const std::stop_token& stop) {
        const char* const file = std::getenv("EDEN_NX2_AUTOPILOT_PICTURE");
        if (file == nullptr || *file == '\0') {
            return;
        }
        SavePicture(file);
        const char* const burst = std::getenv("EDEN_NX2_AUTOPILOT_BURST");
        const int count = burst != nullptr ? std::atoi(burst) : 0;
        for (int i = 0; i < count && !stop.stop_requested(); ++i) {
            SavePicture(fmt::format("{}.{:02}.png", file, i));
        }
        if (count != 0) {
            Say("BURST done");
        }
    }

    void SavePicture(const std::string& file) {
        // The last small picture may still be on its way.
        for (int wait = 0; wait < 40 && system.GPU().Renderer().IsScreenshotPending(); ++wait) {
            std::this_thread::sleep_for(50ms);
        }
        try {
            const std::atomic<bool> never{};
            const auto shot =
                Nx2Debug::CaptureScreenshot(system, 720, std::chrono::seconds{10}, never);
            std::ofstream out{std::filesystem::path{Common::FS::ToU8String(file)},
                              std::ios::binary};
            out.write(reinterpret_cast<const char*>(shot.bytes.data()),
                      static_cast<std::streamsize>(shot.bytes.size()));
            Say(out.flush() ? "PICTURE saved" : "The picture could not be written");
        } catch (const std::exception& error) {
            Say(fmt::format("No picture: {}", error.what()));
        }
    }

    void Record(const std::stop_token& stop) {
        CheckSaves();
        const std::filesystem::path file{
            Common::FS::ToU8String(Common::Autopilot::RecordFile())};
        Say("RECORDING: load the save, walk to the spot and leave the controller alone. This game "
            "runs on a copy of the saves, so nothing it saves is kept");
        Recorder recorder;
        Camera camera{system};
        HID::EmulatedController* controller{};
        size_t groups{};
        while (!stop.stop_requested()) {
            const Moment moment = Look(camera);
            if (auto* const now = Controller()) {
                controller = now;
            }
            Input input;
            if (controller != nullptr) {
                const auto sticks = controller->GetSticks();
                input = Clean(static_cast<u64>(controller->GetNpadButtons().raw),
                              {sticks.left.x, sticks.left.y, sticks.right.x, sticks.right.y});
            }
            const auto state = recorder.See(moment, input);
            if (recorder.Groups() != groups) {
                groups = recorder.Groups();
                Say(fmt::format("Input {} seen", groups));
            }
            if (state == Recorder::State::Failed) {
                Say(fmt::format("GAVE UP: {}. Nothing was recorded", recorder.Reason()));
                return;
            }
            if (state == Recorder::State::Finished) {
                Recording recording = recorder.Result();
                recording.program_id = program_id;
                recording.controller = Name(*controller);
                std::filesystem::path part = file;
                part += ".part";
                {
                    std::ofstream out{part, std::ios::binary};
                    out << Write(recording);
                    if (!out.flush()) {
                        throw std::runtime_error{"the recording could not be written"};
                    }
                }
                std::filesystem::rename(part, file);
                Say(fmt::format("RECORDED {} inputs, {:.0f} draws a frame at the spot. You can "
                                "close the game now",
                                recording.groups.size(), recording.end.draws));
                return;
            }
            std::this_thread::sleep_for(4ms);
        }
        Say("STOPPED before the end. Nothing was recorded");
    }

    void Play(const std::stop_token& stop) {
        CheckSaves();
        const std::filesystem::path file{Common::FS::ToU8String(Common::Autopilot::PlayFile())};
        std::ifstream in{file, std::ios::binary};
        if (!in) {
            throw std::runtime_error{"the recording can't be opened"};
        }
        Recording recording =
            Parse(std::string{std::istreambuf_iterator<char>{in}, std::istreambuf_iterator<char>{}});
        if (recording.program_id != program_id) {
            throw std::runtime_error{fmt::format("the recording is for {:016X}, this is {:016X}",
                                                 recording.program_id, program_id)};
        }
        Say(fmt::format("PLAYING {} inputs on a copy of the saves. Please leave the controller "
                        "alone",
                        recording.groups.size()));
        const std::string recorded_controller = recording.controller;
        // The recording comes from the emulated GPU. The other path counts its draws in the library
        // and may show the picture a little differently.
        const bool nvn = Settings::ResolveNvnHle().hle;
        Say(fmt::format("Graphics path asked for: {}", nvn ? "NVN (VTX-HLE)" : "Emulated GPU"));
        Player player{std::move(recording), &Say, nvn ? 1.5 : 1.0};
        Camera camera{system};
        const auto hands = std::make_shared<Hands>();
        const auto give = [&hands](const Input& input) {
            std::scoped_lock lock{hands->mutex};
            hands->input = input;
        };
        HID::EmulatedController* controller{};
        double without{-1.0};
        Flashes flashes;
        while (!stop.stop_requested()) {
            const Moment moment = Look(camera);
            if (moment.picture) {
                flashes.See(*moment.picture, camera.Last());
            }
            if (auto* const now = Controller(); now != controller) {
                if (controller != nullptr) {
                    controller->SetInputInjector({});
                }
                controller = now;
                if (controller != nullptr) {
                    controller->SetInputInjector([hands] { return hands->Read(); });
                    if (Name(*controller) != recorded_controller) {
                        Say(fmt::format("CAREFUL: this is {}, the recording was made with {}",
                                        Name(*controller), recorded_controller));
                    }
                }
            }
            if (controller != nullptr) {
                without = -1.0;
            } else if (moment.presents > 0) {
                // The real one sleeps, and nobody is there to wake it.
                without = without < 0.0 ? moment.now : without;
                if (moment.now - without > 10.0) {
                    Say("No controller is connected, so player 1 is connected without one");
                    system.HIDCore()
                        .GetEmulatedController(HID::NpadIdType::Player1)
                        ->ConnectWithSupportedFallback();
                    without = moment.now;
                }
            }
            const auto state = player.See(moment);
            give(player.Now());
            if (state != Player::State::Playing) {
                break;
            }
            std::this_thread::sleep_for(4ms);
        }
        if (!stop.stop_requested()) {
            SavePictures(stop);
        }
        // Whether it is the recorded spot or not, the view stands still now.
        auto told = Clock::now();
        while (Flashes::On() && !stop.stop_requested()) {
            if (const auto picture = camera.Poll()) {
                flashes.See(*picture, camera.Last());
            }
            if (Clock::now() - told >= 30s) {
                told = Clock::now();
                flashes.Report();
            }
            std::this_thread::sleep_for(2ms);
        }
        if (player.Current() == Player::State::Arrived) {
            Common::Autopilot::g_arrived.store(true, std::memory_order_release);
            // The sticks stay at rest for as long as the game runs.
            while (!stop.stop_requested()) {
                std::this_thread::sleep_for(50ms);
            }
        }
        if (controller != nullptr) {
            controller->SetInputInjector({});
        }
    }

    System& system;
    const u64 program_id;
    const Clock::time_point start{Clock::now()};
    std::jthread thread; ///< The last member, so it stops first
};

Service::Service(System& system, u64 program_id)
    : impl{std::make_unique<Impl>(system, program_id)} {}

Service::~Service() = default;

std::unique_ptr<Service> MaybeStartService(System& system, u64 program_id) {
    static std::atomic<bool> used{};
    if (!Common::Autopilot::On() || used.exchange(true)) {
        return nullptr;
    }
    return std::make_unique<Service>(system, program_id);
}

} // namespace Core::Autopilot
