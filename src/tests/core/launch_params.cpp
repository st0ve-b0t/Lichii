// SPDX-FileCopyrightText: Copyright 2026 Eden Emulator Project
// SPDX-License-Identifier: GPL-3.0-or-later

#include <cstdlib>
#include <optional>
#include <string>
#include <vector>

#include <catch2/catch_test_macros.hpp>

#include "common/scope_exit.h"
#include "common/settings.h"
#include "core/launch_params.h"

namespace {
class ScopedPosixlyCorrect {
public:
    ScopedPosixlyCorrect() {
        if (const char* existing = std::getenv("POSIXLY_CORRECT")) {
            previous = existing;
        }
#ifdef _WIN32
        _putenv_s("POSIXLY_CORRECT", "1");
#else
        setenv("POSIXLY_CORRECT", "1", 1);
#endif
    }

    ~ScopedPosixlyCorrect() {
        if (previous.has_value()) {
#ifdef _WIN32
            _putenv_s("POSIXLY_CORRECT", previous->c_str());
#else
            setenv("POSIXLY_CORRECT", previous->c_str(), 1);
#endif
        } else {
#ifdef _WIN32
            _putenv_s("POSIXLY_CORRECT", "");
#else
            unsetenv("POSIXLY_CORRECT");
#endif
        }
    }

    ScopedPosixlyCorrect(const ScopedPosixlyCorrect&) = delete;
    ScopedPosixlyCorrect& operator=(const ScopedPosixlyCorrect&) = delete;

private:
    std::optional<std::string> previous;
};

Core::LaunchParams Parse(std::vector<std::string> args) {
    std::vector<char*> argv;
    for (auto& arg : args) {
        argv.push_back(arg.data());
    }
    argv.push_back(nullptr);
    return Core::ParseLaunchParams(static_cast<int>(args.size()), argv.data());
}

std::optional<std::string> Information(std::vector<std::string> args) {
    std::vector<char*> argv;
    for (auto& arg : args) {
        argv.push_back(arg.data());
    }
    argv.push_back(nullptr);
    return Core::LaunchInformationText(static_cast<int>(args.size()), argv.data());
}
} // namespace

TEST_CASE("LaunchInformationText answers -h and --help", "[core][launch_params]") {
    for (const char* option : {"-h", "--help"}) {
        const auto text = Information({"lichii", option});
        REQUIRE(text.has_value());
        CHECK(text->starts_with("Usage: lichii [options] <filename>\n"));
        CHECK(text->find("-h, --help            Display this help and exit\n") !=
              std::string::npos);
    }
}

TEST_CASE("LaunchInformationText answers -v and --version", "[core][launch_params]") {
    for (const char* option : {"-v", "--version"}) {
        const auto text = Information({"lichii", option});
        REQUIRE(text.has_value());
        CHECK(text->starts_with("Lichii "));
        CHECK(text->ends_with("\n"));
        CHECK(text->find("Usage:") == std::string::npos);
    }
}

TEST_CASE("LaunchInformationText finds the option among other arguments", "[core][launch_params]") {
    CHECK(Information({"lichii", "game.nsp", "-h"}).has_value());
    CHECK(Information({"lichii", "-f", "-g", "game.nsp", "--version"}).has_value());
    // -u takes a name without a system to look it up in.
    CHECK(Information({"lichii", "-u", "Alice", "-v"}).has_value());
    const auto both = Information({"lichii", "-v", "-h"});
    REQUIRE(both.has_value());
    CHECK(both->starts_with("Lichii "));
    CHECK(both->find("Usage: lichii") != std::string::npos);
}

TEST_CASE("-d and --debug take a GDB stub port from 1 to 65535", "[core][launch_params]") {
    CHECK(Parse({"lichii", "-d", "6545"}).override_gdb_port == 6545);
    CHECK(Parse({"lichii", "--debug", "1", "-g", "game.nsp"}).override_gdb_port == 1);
    CHECK(Parse({"lichii", "--debug=65535"}).override_gdb_port == 65535);
    CHECK_FALSE(Parse({"lichii"}).override_gdb_port.has_value());
    for (const char* port : {"0", "65536", "-1", "12x", "port", ""}) {
        CHECK_FALSE(Parse({"lichii", "-d", port}).override_gdb_port.has_value());
    }
}

TEST_CASE("-d runs the GDB stub without changing the saved settings", "[core][launch_params]") {
    const bool saved_enabled = Settings::values.use_gdbstub.GetValue();
    const u16 saved_port = Settings::values.gdbstub_port.GetValue();
    Settings::values.use_gdbstub = false;
    CHECK_FALSE(Settings::IsGdbStubEnabled());
    CHECK(Settings::GdbStubPort() == Settings::values.gdbstub_port.GetValue());

    // Left set, every program a later test boots would wait for a debugger.
    SCOPE_EXIT {
        Settings::SetGdbStubLaunchPort(std::nullopt);
    };
    Core::ApplyLaunchParams(Parse({"lichii", "-d", "7000"}));
    CHECK(Settings::IsGdbStubEnabled());
    CHECK(Settings::GdbStubPort() == 7000);
    CHECK_FALSE(Settings::values.use_gdbstub.GetValue());
    CHECK(Settings::values.gdbstub_port.GetValue() == saved_port);

    Settings::values.use_gdbstub = saved_enabled;
}

TEST_CASE("LaunchInformationText leaves other launches to the frontend", "[core][launch_params]") {
    CHECK_FALSE(Information({"lichii"}).has_value());
    CHECK_FALSE(Information({"lichii", "game.nsp"}).has_value());
    CHECK_FALSE(Information({"lichii", "-f", "-g", "game.nsp"}).has_value());
    CHECK_FALSE(Information({"lichii", "-qlaunch"}).has_value());
    CHECK_FALSE(Information({"lichii", "-hlaunch"}).has_value());
    CHECK_FALSE(Information({"lichii", "-setup"}).has_value());
    CHECK_FALSE(Information({"lichii", "--unknown-option"}).has_value());
    // --program and -x/--filter read the next argument, which a last option does not have.
    CHECK_FALSE(Information({"lichii", "--program"}).has_value());
    CHECK_FALSE(Information({"lichii", "-x"}).has_value());
    CHECK_FALSE(Information({"lichii", "--filter"}).has_value());
    CHECK_FALSE(Core::LaunchInformationText(0, nullptr).has_value());
    const auto empty_params = Core::ParseLaunchParams(0, nullptr);
    CHECK(empty_params.argv0.empty());
    CHECK(empty_params.filepath.empty());
    // Each parse starts over, after one that stopped part way.
    CHECK(Information({"lichii", "--help"}).has_value());
}

TEST_CASE("Legacy single-dash launch flags are not split as short options",
          "[core][launch_params]") {
    const auto qlaunch = Parse({"lichii", "-qlaunch"});
    CHECK(qlaunch.launch_qlaunch);
    CHECK_FALSE(qlaunch.launch_hlaunch);
    CHECK_FALSE(qlaunch.launch_setup);
    CHECK_FALSE(qlaunch.selected_user.has_value());
    CHECK(qlaunch.selected_user_name.empty());
    CHECK(qlaunch.filepath.empty());
    CHECK(qlaunch.argv0 == "lichii");

    const auto hlaunch = Parse({"lichii", "-hlaunch"});
    CHECK(hlaunch.launch_hlaunch);
    CHECK_FALSE(hlaunch.launch_qlaunch);
    CHECK_FALSE(hlaunch.launch_setup);
    CHECK_FALSE(hlaunch.print_help);
    CHECK_FALSE(hlaunch.selected_user.has_value());
    CHECK(hlaunch.selected_user_name.empty());

    const auto setup = Parse({"lichii", "-setup"});
    CHECK(setup.launch_setup);
    CHECK_FALSE(setup.launch_qlaunch);
    CHECK_FALSE(setup.launch_hlaunch);
    CHECK_FALSE(setup.force_single_core);
    CHECK_FALSE(setup.selected_user.has_value());
    CHECK(setup.selected_user_name.empty());
}

TEST_CASE("Legacy launch flags combine cleanly with other options", "[core][launch_params]") {
    const auto q_then_f = Parse({"lichii", "-qlaunch", "-f"});
    CHECK(q_then_f.launch_qlaunch);
    CHECK(q_then_f.fullscreen);
    CHECK(q_then_f.selected_user_name.empty());

    const auto f_then_q = Parse({"lichii", "-f", "-qlaunch"});
    CHECK(f_then_q.launch_qlaunch);
    CHECK(f_then_q.fullscreen);
    CHECK(f_then_q.selected_user_name.empty());

    const auto user_index = Parse({"lichii", "-u", "1", "-qlaunch"});
    CHECK(user_index.launch_qlaunch);
    CHECK(user_index.selected_user == 1);
    CHECK(user_index.selected_user_name.empty());

    const auto user_name = Parse({"lichii", "-u", "alice", "-qlaunch"});
    CHECK(user_name.launch_qlaunch);
    CHECK_FALSE(user_name.selected_user.has_value());
    CHECK(user_name.selected_user_name == "alice");

    const auto clustered_user = Parse({"lichii", "-fu", "2", "-qlaunch"});
    CHECK(clustered_user.launch_qlaunch);
    CHECK(clustered_user.fullscreen);
    CHECK(clustered_user.selected_user == 2);

    const auto inline_user = Parse({"lichii", "-u3", "-qlaunch"});
    CHECK(inline_user.launch_qlaunch);
    CHECK(inline_user.selected_user == 3);

    const auto after_display = Parse({"lichii", "--display", "1", "-qlaunch"});
    CHECK(after_display.launch_qlaunch);
    CHECK(after_display.display_index == 1);

    const auto after_display_eq = Parse({"lichii", "--display=2", "-qlaunch"});
    CHECK(after_display_eq.launch_qlaunch);
    CHECK(after_display_eq.display_index == 2);

    const auto after_clear_nup = Parse({"lichii", "--clear-nup-name", "-qlaunch"});
    CHECK(after_clear_nup.launch_qlaunch);
    CHECK(after_clear_nup.edit_nup_name == std::string{});

    const auto after_big_picture = Parse({"lichii", "--big-picture", "-qlaunch"});
    CHECK(after_big_picture.launch_qlaunch);
    CHECK(after_big_picture.big_picture);

    const auto after_double_dash = Parse({"lichii", "--", "-qlaunch"});
    CHECK_FALSE(after_double_dash.launch_qlaunch);
    CHECK(after_double_dash.filepath == "-qlaunch");
    CHECK(after_double_dash.selected_user_name.empty());

    const auto hlaunch_after_dash = Parse({"lichii", "-qlaunch", "--", "-hlaunch"});
    CHECK(hlaunch_after_dash.launch_qlaunch);
    CHECK_FALSE(hlaunch_after_dash.launch_hlaunch);
    CHECK_FALSE(hlaunch_after_dash.print_help);
    CHECK(hlaunch_after_dash.filepath == "-hlaunch");

    const auto setup_after_dash = Parse({"lichii", "--", "-setup"});
    CHECK_FALSE(setup_after_dash.launch_setup);
    CHECK_FALSE(setup_after_dash.force_single_core);
    CHECK(setup_after_dash.filepath == "-setup");

    const auto dash_as_game_value = Parse({"lichii", "-g", "--", "-qlaunch"});
    CHECK(dash_as_game_value.launch_qlaunch);
    CHECK(dash_as_game_value.filepath == "--");
}

TEST_CASE("Legacy launch flag names as option values are not intercepted",
          "[core][launch_params]") {
    const auto game_value = Parse({"lichii", "-g", "-qlaunch"});
    CHECK_FALSE(game_value.launch_qlaunch);
    CHECK(game_value.filepath == "-qlaunch");

    const auto long_game_value = Parse({"lichii", "--game", "-qlaunch"});
    CHECK_FALSE(long_game_value.launch_qlaunch);
    CHECK(long_game_value.filepath == "-qlaunch");

    const auto config_value = Parse({"lichii", "-c", "-setup"});
    CHECK_FALSE(config_value.launch_setup);
    CHECK(config_value.config_path == "-setup");

    const auto user_value = Parse({"lichii", "-u", "-hlaunch"});
    CHECK_FALSE(user_value.launch_hlaunch);
    CHECK_FALSE(user_value.print_help);
    CHECK(user_value.selected_user_name == "-hlaunch");

    const auto debug_value = Parse({"lichii", "-d", "-qlaunch"});
    CHECK_FALSE(debug_value.launch_qlaunch);
    CHECK_FALSE(debug_value.override_gdb_port.has_value());

    const auto display_value = Parse({"lichii", "--display", "-qlaunch"});
    CHECK_FALSE(display_value.launch_qlaunch);
    CHECK(display_value.display_index == -1);

    const auto nup_name_value = Parse({"lichii", "--nup-name", "-qlaunch"});
    CHECK_FALSE(nup_name_value.launch_qlaunch);
    CHECK(nup_name_value.edit_nup_name == "-qlaunch");

    const auto filter_value = Parse({"lichii", "-x", "-qlaunch"});
    CHECK_FALSE(filter_value.launch_qlaunch);
    CHECK(filter_value.log_filter == "-qlaunch");

    const auto long_filter_value = Parse({"lichii", "--filter", "-qlaunch"});
    CHECK_FALSE(long_filter_value.launch_qlaunch);
    CHECK(long_filter_value.log_filter == "-qlaunch");

    const auto clustered_filter_value = Parse({"lichii", "-fx", "-setup"});
    CHECK(clustered_filter_value.fullscreen);
    CHECK_FALSE(clustered_filter_value.launch_setup);
    CHECK(clustered_filter_value.log_filter == "-setup");

    const auto program_value = Parse({"lichii", "--program", "-qlaunch"});
    CHECK_FALSE(program_value.launch_qlaunch);
    CHECK(program_value.program_args == "-qlaunch");

    const auto short_program_value = Parse({"lichii", "-p", "-qlaunch"});
    CHECK_FALSE(short_program_value.launch_qlaunch);

    const auto short_program_two_values = Parse({"lichii", "-p", "ignored", "-setup"});
    CHECK_FALSE(short_program_two_values.launch_setup);
    CHECK(short_program_two_values.program_args == "-setup");

    const auto attached_short_program = Parse({"lichii", "-pVAL", "-setup"});
    CHECK_FALSE(attached_short_program.launch_setup);
    CHECK(attached_short_program.program_args == "-setup");

    const auto long_program_eq = Parse({"lichii", "--program=VAL", "-setup"});
    CHECK_FALSE(long_program_eq.launch_setup);
    CHECK(long_program_eq.program_args == "-setup");

    const auto inline_filter_then_setup = Parse({"lichii", "-xg", "-setup"});
    CHECK(inline_filter_then_setup.launch_setup);
    CHECK(inline_filter_then_setup.log_filter == "g");

    const auto long_filter_eq = Parse({"lichii", "--filter=-qlaunch", "-setup"});
    CHECK(long_filter_eq.launch_setup);
    CHECK_FALSE(long_filter_eq.launch_qlaunch);
    CHECK(long_filter_eq.log_filter == "-qlaunch");
}

TEST_CASE("Short-option cluster with -x uses standard required_argument semantics",
          "[core][launch_params]") {
    const auto trailing_cluster = Parse({"lichii", "-xf"});
    CHECK(trailing_cluster.log_filter == "f");
    CHECK_FALSE(trailing_cluster.fullscreen);

    const auto positional_before_cluster = Parse({"lichii", "game.nsp", "-xf"});
    CHECK(positional_before_cluster.filepath == "game.nsp");
    CHECK(positional_before_cluster.log_filter == "f");
    CHECK_FALSE(positional_before_cluster.fullscreen);

    const auto cluster_before_qlaunch = Parse({"lichii", "-xf", "-qlaunch"});
    CHECK(cluster_before_qlaunch.log_filter == "f");
    CHECK(cluster_before_qlaunch.launch_qlaunch);
    CHECK_FALSE(cluster_before_qlaunch.fullscreen);

    const auto double_x_cluster = Parse({"lichii", "-xxf", "foo"});
    CHECK(double_x_cluster.log_filter == "xf");
    CHECK(double_x_cluster.filepath == "foo");
    CHECK_FALSE(double_x_cluster.fullscreen);

    const auto game_x_then_cluster = Parse({"lichii", "-gx", "-xf"});
    CHECK(game_x_then_cluster.filepath == "x");
    CHECK(game_x_then_cluster.log_filter == "f");
    CHECK_FALSE(game_x_then_cluster.fullscreen);

    const auto trailing_filter = Parse({"lichii", "game.nsp", "-x", "*:Info"});
    CHECK(trailing_filter.filepath == "game.nsp");
    CHECK(trailing_filter.log_filter == "*:Info");

    const auto trailing_long_filter = Parse({"lichii", "game.nsp", "--filter", "*:Info"});
    CHECK(trailing_long_filter.filepath == "game.nsp");
    CHECK(trailing_long_filter.log_filter == "*:Info");

    const auto trailing_long_filter_eq = Parse({"lichii", "game.nsp", "--filter=*:Info"});
    CHECK(trailing_long_filter_eq.filepath == "game.nsp");
    CHECK(trailing_long_filter_eq.log_filter == "*:Info");

    const auto trailing_fx_filter = Parse({"lichii", "game.nsp", "-fx", "*:Info"});
    CHECK(trailing_fx_filter.filepath == "game.nsp");
    CHECK(trailing_fx_filter.fullscreen);
    CHECK(trailing_fx_filter.log_filter == "*:Info");

    const auto cluster_then_help_and_filter =
        Parse({"lichii", "game.nsp", "-xfullscr", "--help", "-x", "*:Info"});
    CHECK(cluster_then_help_and_filter.filepath == "game.nsp");
    CHECK_FALSE(cluster_then_help_and_filter.fullscreen);
    CHECK(cluster_then_help_and_filter.print_help);
    CHECK(cluster_then_help_and_filter.log_filter == "*:Info");
}

TEST_CASE("POSIXLY_CORRECT still parses options after positional arguments",
          "[core][launch_params]") {
    ScopedPosixlyCorrect guard;

    CHECK(Information({"lichii", "game.nsp", "-h"}).has_value());
    CHECK_FALSE(Information({"lichii", "game.nsp", "--", "-h"}).has_value());

    const auto game_then_fullscreen = Parse({"lichii", "game.nsp", "-f"});
    CHECK(game_then_fullscreen.filepath == "game.nsp");
    CHECK(game_then_fullscreen.fullscreen);

    const auto two_positionals = Parse({"lichii", "first.nsp", "-f", "second.nsp"});
    CHECK(two_positionals.fullscreen);
    CHECK(two_positionals.filepath == "second.nsp");

    const auto with_qlaunch = Parse({"lichii", "game.nsp", "-qlaunch", "-f"});
    CHECK(with_qlaunch.launch_qlaunch);
    CHECK(with_qlaunch.fullscreen);
    CHECK(with_qlaunch.filepath == "game.nsp");

    const auto dash_stops_options = Parse({"lichii", "game.nsp", "--", "-h"});
    CHECK_FALSE(dash_stops_options.print_help);
    CHECK(dash_stops_options.filepath == "-h");
}

#ifdef _WIN32
TEST_CASE("Windows argv_w positional lookup stays aligned after getopt_long permutation",
          "[core][launch_params]") {
    std::vector<std::string> args = {"lichii", "first.nsp", "-f", "-h"};
    std::vector<std::wstring> args_w = {L"lichii", L"\u30b2\u30fc\u30e0.nsp", L"-f", L"-h"};
    std::vector<char*> argv;
    std::vector<wchar_t*> argv_w;
    for (auto& arg : args) {
        argv.push_back(arg.data());
    }
    for (auto& arg : args_w) {
        argv_w.push_back(arg.data());
    }
    argv.push_back(nullptr);
    argv_w.push_back(nullptr);

    const auto params = Core::ParseLaunchParams(static_cast<int>(args.size()), argv.data(),
                                                argv_w.data());
    CHECK(params.fullscreen);
    CHECK(params.print_help);
    CHECK(params.filepath == "\xe3\x82\xb2\xe3\x83\xbc\xe3\x83\xa0.nsp");

    // With a legacy flag stripped before getopt_long, the path must still resolve to argv_w[2].
    std::vector<std::string> single_args = {"lichii", "-qlaunch", "first.nsp", "-f", "-h"};
    std::vector<std::wstring> single_args_w = {L"lichii", L"-qlaunch", L"\u30b2\u30fc\u30e0.nsp",
                                               L"-f", L"-h"};
    std::vector<char*> single_argv;
    std::vector<wchar_t*> single_argv_w;
    for (auto& arg : single_args) {
        single_argv.push_back(arg.data());
    }
    for (auto& arg : single_args_w) {
        single_argv_w.push_back(arg.data());
    }
    single_argv.push_back(nullptr);
    single_argv_w.push_back(nullptr);

    const auto single_params = Core::ParseLaunchParams(
        static_cast<int>(single_args.size()), single_argv.data(), single_argv_w.data());
    CHECK(single_params.launch_qlaunch);
    CHECK(single_params.fullscreen);
    CHECK(single_params.print_help);
    CHECK(single_params.filepath == "\xe3\x82\xb2\xe3\x83\xbc\xe3\x83\xa0.nsp");

    // Two positionals separated by an option must not hang and must align with argv_w[3].
    std::vector<std::string> two_args = {"lichii", "first.nsp", "-f", "second.nsp"};
    std::vector<std::wstring> two_args_w = {L"lichii", L"\u30b2\u30fc\u30e01.nsp", L"-f",
                                            L"\u30b2\u30fc\u30e02.nsp"};
    std::vector<char*> two_argv;
    std::vector<wchar_t*> two_argv_w;
    for (auto& arg : two_args) {
        two_argv.push_back(arg.data());
    }
    for (auto& arg : two_args_w) {
        two_argv_w.push_back(arg.data());
    }
    two_argv.push_back(nullptr);
    two_argv_w.push_back(nullptr);

    const auto two_params = Core::ParseLaunchParams(static_cast<int>(two_args.size()),
                                                    two_argv.data(), two_argv_w.data());
    CHECK(two_params.fullscreen);
    CHECK(two_params.filepath == "\xe3\x82\xb2\xe3\x83\xbc\xe3\x83\xa0" "2.nsp");

    // Duplicate char* pointers in argv must still map to each positional's exact argv_w slot.
    std::string app_name = "lichii";
    std::string shared_narrow = "?.nsp";
    std::string flag_f = "-f";
    char* dup_argv[] = {app_name.data(), shared_narrow.data(), flag_f.data(), shared_narrow.data(),
                        nullptr};
    std::vector<std::wstring> dup_args_w = {L"lichii", L"\u30b2\u30fc\u30e01.nsp", L"-f",
                                            L"\u30b2\u30fc\u30e02.nsp"};
    wchar_t* dup_argv_w[] = {dup_args_w[0].data(), dup_args_w[1].data(), dup_args_w[2].data(),
                             dup_args_w[3].data(), nullptr};
    const auto dup_params = Core::ParseLaunchParams(4, dup_argv, dup_argv_w, 4);
    CHECK(dup_params.fullscreen);
    CHECK(dup_params.filepath == "\xe3\x82\xb2\xe3\x83\xbc\xe3\x83\xa0" "2.nsp");

    // Mismatched argc_w falls back safely to narrow argv instead of reading out-of-bounds argv_w.
    wchar_t* short_argv_w[] = {dup_args_w[0].data(), dup_args_w[1].data(), nullptr};
    const auto mismatch_params = Core::ParseLaunchParams(
        static_cast<int>(two_args.size()), two_argv.data(), short_argv_w, 2);
    CHECK(mismatch_params.fullscreen);
    CHECK(mismatch_params.filepath == "second.nsp");
}
#endif

TEST_CASE("Legacy launch flags preserve -h/-v and reset across repeated parses",
          "[core][launch_params]") {
    const auto qlaunch_version = Information({"lichii", "-qlaunch", "-v"});
    REQUIRE(qlaunch_version.has_value());
    CHECK(qlaunch_version->starts_with("Lichii "));

    const auto qlaunch_help = Information({"lichii", "-qlaunch", "-h"});
    REQUIRE(qlaunch_help.has_value());
    CHECK(qlaunch_help->starts_with("Usage: lichii"));

    CHECK_FALSE(Information({"lichii", "-hlaunch"}).has_value());

    const auto first = Parse({"lichii", "-qlaunch", "-f"});
    CHECK(first.launch_qlaunch);
    CHECK(first.fullscreen);

    const auto second = Parse({"lichii", "-setup"});
    CHECK(second.launch_setup);
    CHECK_FALSE(second.launch_qlaunch);
    CHECK_FALSE(second.fullscreen);
    CHECK_FALSE(second.force_single_core);

    const auto third = Parse({"lichii", "-u", "0", "-hlaunch"});
    CHECK(third.launch_hlaunch);
    CHECK_FALSE(third.launch_setup);
    CHECK(third.selected_user == 0);
    CHECK_FALSE(third.print_help);
}
