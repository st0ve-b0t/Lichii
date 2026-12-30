// SPDX-FileCopyrightText: Copyright 2026 Eden Emulator Project
// SPDX-License-Identifier: GPL-3.0-or-later

#include <algorithm>
#include <atomic>
#include <chrono>
#include <fstream>
#include <initializer_list>
#include <iterator>
#include <mutex>
#include <optional>
#include <stop_token>
#include <thread>
#include <utility>
#include <vector>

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

/// Asks the renderer for small screenshots and never waits for one.
class Camera {
public:
    explicit Camera(System& system_) : system{system_} {}

    std::optional<Picture> Poll() {
        std::optional<Picture> picture;
        if (shot && shot->done.load(std::memory_order_acquire)) {
            picture = Shrink(shot->pixels, layout.width, layout.height, shot->invert_y);
            shot.reset();
        }
        const auto now = Clock::now();
        if (!shot && now - asked >= 200ms) {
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

private:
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

/// When the game presented, to about a millisecond.
class Frames {
public:
    Frames() {
        thread = std::jthread{[this](std::stop_token stop) {
            Common::SetCurrentThreadName("AutopilotFrames");
            u64 last = g_nx2_present_count.load(std::memory_order_relaxed);
            while (!stop.stop_requested()) {
                const u64 now = g_nx2_present_count.load(std::memory_order_relaxed);
                if (now != last) {
                    last = now;
                    std::scoped_lock lock{mutex};
                    times.push_back(Clock::now());
                }
                std::this_thread::sleep_for(1ms);
            }
        }};
    }

    std::string Report(Clock::time_point from, Clock::time_point to) const {
        std::scoped_lock lock{mutex};
        size_t frames{}, late{};
        double worst{};
        Clock::time_point before = from;
        for (const auto& at : times) {
            if (at < from || at >= to) {
                continue;
            }
            const double ms = std::chrono::duration<double, std::milli>(at - before).count();
            before = at;
            ++frames;
            late += ms > 50.0 ? 1 : 0;
            worst = (std::max)(worst, ms);
        }
        worst = (std::max)(worst, std::chrono::duration<double, std::milli>(to - before).count());
        const double seconds = std::chrono::duration<double>(to - from).count();
        return fmt::format("{:.1f} fps, worst frame {:.0f} ms, {} over 50 ms",
                           static_cast<double>(frames) / seconds, worst, late);
    }

private:
    mutable std::mutex mutex;
    std::vector<Clock::time_point> times;
    std::jthread thread; ///< The last member, so it stops first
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
    void SavePicture() {
        const char* const file = std::getenv("EDEN_NX2_AUTOPILOT_PICTURE");
        if (file != nullptr && *file != '\0') {
            SavePicture(file);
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

    static bool Wait(const std::stop_token& stop, std::chrono::milliseconds time) {
        for (const auto end = Clock::now() + time; Clock::now() < end;) {
            if (stop.stop_requested()) {
                return false;
            }
            std::this_thread::sleep_for(5ms);
        }
        return !stop.stop_requested();
    }

    /// EDEN_NX2_AUTOPILOT_CHECK=fullscreen, menu or rumble: what to do at the spot, for bug reports
    /// that need somebody there. Pictures go to <EDEN_NX2_AUTOPILOT_CHECK_PICTURES>NN-what.png.
    void Check(const std::stop_token& stop, const std::string& what, Camera& camera, Hands& hands,
               HID::EmulatedController* controller) {
        Say(fmt::format("CHECK {} begins", what));
        const Frames frames;
        const auto timed = [&](const std::string& name, const auto& act) {
            const auto from = Clock::now();
            const bool go_on = act();
            Say(fmt::format("CHECK {}: {}: {}", what, name, frames.Report(from, Clock::now())));
            return go_on;
        };
        const auto still = [&](std::chrono::milliseconds time) {
            return timed("nothing pressed", [&] { return Wait(stop, time); });
        };
        bool done{};
        if (what == "fullscreen") {
            done = still(10s) && CheckFullscreen(stop, timed) && still(10s);
        } else if (what == "menu") {
            done = still(5s) && CheckMenu(stop, timed, camera, hands);
        } else if (what == "rumble") {
            done = still(20s) && CheckRumble(stop, timed, controller) && still(20s);
        } else {
            Say(fmt::format("CHECK {} is not known", what));
        }
        if (!stop.stop_requested()) {
            Say(fmt::format("CHECK {} {}", what, done ? "FINISHED" : "GAVE UP"));
        }
    }

    bool CheckFullscreen(const std::stop_token& stop, const auto& timed) {
        // Slow ones first, then a few in quick succession.
        for (u32 count = 1; count <= 16; ++count) {
            const bool go_on = timed(fmt::format("switch {}", count), [&] {
                Common::Autopilot::g_fullscreen_asked.fetch_add(1, std::memory_order_acq_rel);
                return Wait(stop, count <= 12 ? 5000ms : 700ms);
            });
            if (!go_on) {
                return false;
            }
        }
        return true;
    }

    bool CheckRumble(const std::stop_token& stop, const auto& timed,
                     HID::EmulatedController* controller) {
        if (controller == nullptr) {
            Say("CHECK rumble: no controller");
            return false;
        }
        Say(fmt::format("CHECK rumble: vibration is {} in the settings",
                        Settings::values.vibration_enabled ? "on" : "off"));
        std::vector<double> calls;
        u32 taken{};
        const auto send = [&](f32 strength) {
            HID::VibrationValue value = HID::DEFAULT_VIBRATION_VALUE;
            value.low_amplitude = value.high_amplitude = strength;
            for (const auto side : {HID::DeviceIndex::Left, HID::DeviceIndex::Right}) {
                const auto before = Clock::now();
                taken += controller->SetVibration(side, value) ? 1 : 0;
                calls.push_back(
                    std::chrono::duration<double, std::milli>(Clock::now() - before).count());
            }
        };
        const bool go_on = timed("rumble twice a second", [&] {
            for (u32 count = 0; count < 40; ++count) {
                send(count % 2 == 0 ? 0.5f : 0.8f);
                if (!Wait(stop, 150ms)) {
                    break;
                }
                send(0.0f);
                if (!Wait(stop, 350ms)) {
                    break;
                }
            }
            send(0.0f);
            return !stop.stop_requested();
        });
        std::ranges::sort(calls);
        Say(fmt::format("CHECK rumble: {} calls, {} taken by the controller, middle {:.2f} ms, "
                        "slowest {:.2f} ms",
                        calls.size(), taken, calls[calls.size() / 2], calls.back()));
        return go_on;
    }

    bool CheckMenu(const std::stop_token& stop, const auto& timed, Camera& camera, Hands& hands) {
        u32 pictures{};
        const auto save = [&](const std::string& name) {
            if (const char* const start = std::getenv("EDEN_NX2_AUTOPILOT_CHECK_PICTURES")) {
                SavePicture(fmt::format("{}{:02}-{}.png", start, ++pictures, name));
            }
        };
        const auto look = [&]() -> std::optional<Picture> {
            camera.Poll(); // It may be from before the press.
            for (u32 tries = 0, seen = 0; tries < 400 && !stop.stop_requested(); ++tries) {
                if (auto picture = camera.Poll(); picture && ++seen == 2) {
                    return picture;
                }
                std::this_thread::sleep_for(10ms);
            }
            return std::nullopt;
        };
        const auto press = [&](HID::NpadButton button) {
            const auto set = [&](u64 buttons) {
                std::scoped_lock lock{hands.mutex};
                hands.input.buttons = buttons;
            };
            set(static_cast<u64>(button));
            const bool go_on = Wait(stop, 120ms);
            set(0);
            return go_on;
        };
        // Which button does it is up to the game, so the first that changes the picture counts.
        const auto change =
            [&](const std::string& name,
                std::initializer_list<std::pair<const char*, HID::NpadButton>> buttons)
            -> std::optional<HID::NpadButton> {
            for (const auto& [label, button] : buttons) {
                const auto before = look();
                if (!before || !press(button)) {
                    return std::nullopt;
                }
                save(fmt::format("{}-{}-at-once", name, label)); // The noise goes after seconds.
                if (!Wait(stop, 1500ms)) {
                    return std::nullopt;
                }
                const auto after = look();
                const double difference = after ? Difference(*before, *after) : 0.0;
                Say(fmt::format("CHECK menu: {} with {}: the picture changed by {:.1f}", name,
                                label, difference));
                if (difference > 2.0) {
                    return button;
                }
            }
            return std::nullopt;
        };
        if (!change("open", {{"Plus", HID::NpadButton::Plus},
                             {"X", HID::NpadButton::X},
                             {"Minus", HID::NpadButton::Minus}})) {
            Say("CHECK menu: no button opened a menu");
            return false;
        }
        save("menu");
        if (!timed("menu open, nothing pressed", [&] { return Wait(stop, 10s); })) {
            return false;
        }
        // Left: the last tab on the right has no pictures of items.
        const auto tab = change("tab", {{"L", HID::NpadButton::L},
                                        {"ZL", HID::NpadButton::ZL},
                                        {"R", HID::NpadButton::R},
                                        {"ZR", HID::NpadButton::ZR}});
        for (u32 round = 0; round < 4; ++round) {
            const bool go_on = timed(fmt::format("moving in the menu, round {}", round + 1), [&] {
                for (const auto& [label, button] : {std::pair{"Right", HID::NpadButton::Right},
                                                    std::pair{"Down", HID::NpadButton::Down},
                                                    std::pair{"Right", HID::NpadButton::Right},
                                                    std::pair{"Left", HID::NpadButton::Left}}) {
                    if (!press(button) || !Wait(stop, 1000ms)) {
                        return false;
                    }
                }
                return true;
            });
            if (!go_on) {
                return false;
            }
            press(round % 2 == 0 ? HID::NpadButton::Right : HID::NpadButton::Down);
            save(fmt::format("round{}-item-at-once", round + 1));
            Wait(stop, 3s);
            save(fmt::format("round{}-item-later", round + 1));
            if (tab) {
                press(*tab);
                save(fmt::format("round{}-tab-at-once", round + 1));
                Wait(stop, 3s);
                save(fmt::format("round{}-tab-later", round + 1));
            }
        }
        return !stop.stop_requested();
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
        while (!stop.stop_requested()) {
            const Moment moment = Look(camera);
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
            SavePicture();
        }
        if (player.Current() == Player::State::Arrived) {
            Common::Autopilot::g_arrived.store(true, std::memory_order_release);
            if (const char* const check = std::getenv("EDEN_NX2_AUTOPILOT_CHECK")) {
                Check(stop, check, camera, *hands, controller);
            }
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
