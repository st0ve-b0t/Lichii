// SPDX-FileCopyrightText: Copyright 2026 Eden Emulator Project
// SPDX-License-Identifier: GPL-3.0-or-later

#include <algorithm>
#include <cctype>
#include <cstdlib>
#include <regex>
#include <string>
#include <string_view>
#include <vector>

#include <fmt/format.h>

#include "common/assert.h"
#include "common/logging.h"
#include "common/settings.h"
#include "common/string_util.h"
#include "common/scm_rev.h"
#include "core/core.h"
#include "core/hle/service/acc/profile_manager.h"
#include "core/launch_params.h"
#include "lichii_cmd/emu_window/display_target.h"

#undef _UNICODE
#include <getopt.h>
#ifndef _MSC_VER
#include <unistd.h>
#endif

namespace Core {
namespace {
const option* FindLongOption(std::string_view name, const option* long_options) {
    if (name.empty()) {
        return nullptr;
    }
    const option* prefix_match = nullptr;
    bool ambiguous = false;
    for (const option* opt = long_options; opt->name != nullptr; ++opt) {
        const std::string_view opt_name{opt->name};
        if (opt_name == name) {
            return opt;
        }
        if (opt_name.starts_with(name)) {
            if (prefix_match != nullptr) {
                ambiguous = true;
            } else {
                prefix_match = opt;
            }
        }
    }
    return ambiguous ? nullptr : prefix_match;
}

int OptionConsumedArgs(std::string_view arg, std::string_view short_options,
                       const option* long_options) {
    if (arg.size() < 2 || arg[0] != '-') {
        return 0;
    }
    if (arg[1] == '-') {
        const std::string_view rest = arg.substr(2);
        const std::size_t eq = rest.find('=');
        const bool has_inline_value = eq != std::string_view::npos;
        const option* opt = FindLongOption(rest.substr(0, eq), long_options);
        if (opt == nullptr) {
            return 0;
        }
        if (opt->has_arg == required_argument) {
            return has_inline_value ? 0 : 1;
        }
        // case 'p' unconditionally reads argv[optind] when available.
        return opt->val == 'p' ? 1 : 0;
    }
    int optind_offset = 0;
    for (std::size_t i = 1; i < arg.size(); ++i) {
        const char c = arg[i];
        if (i + 1 == arg.size()) {
            ++optind_offset;
        }
        const std::size_t pos = short_options.find(c);
        if (pos == std::string_view::npos || short_options[pos] == ':') {
            continue;
        }
        if (pos + 1 < short_options.size() && short_options[pos + 1] == ':') {
            // getopt_long advances optind past either the inline value or the next token.
            ++optind_offset;
            if (c == 'p') {
                // case 'p' also unconditionally reads argv[optind] and increments optind.
                ++optind_offset;
            }
            break;
        }
    }
    return std::max(0, optind_offset - 1);
}

// Without a system -u is not looked up.
LaunchParams Parse(Core::System* system, int argc, char *argv[],
                   [[maybe_unused]] wchar_t *argv_w[],
                   [[maybe_unused]] int argc_w) noexcept {
    LaunchParams p{};
    if (argc <= 0 || argv == nullptr) {
        return p;
    }
#ifdef _WIN32
    if (argc_w >= 0 && argc_w != argc) {
        argv_w = nullptr;
    }
#endif
    // 0 restarts getopt, so a second parse in the same process starts over.
    optind = 0;

    static constexpr std::string_view short_options = "d:c:fhg:m:p:u:vi:nsx:";
    int option_index = 0;
    static const struct option long_options[] = {
        // clang-format off
        {"debug", required_argument, 0, 'd'},
        {"config", required_argument, 0, 'c'},
        {"fullscreen", no_argument, 0, 'f'},
        {"big-picture", no_argument, 0, 0x109},
        {"help", no_argument, 0, 'h'},
        {"game", required_argument, 0, 'g'},
        {"multiplayer", required_argument, 0, 'm'},
        {"program", optional_argument, 0, 'p'},
        {"user", required_argument, 0, 'u'},
        {"version", no_argument, 0, 'v'},
        {"input-profile", required_argument, 0, 'i'},
        {"null-render", no_argument, 0, 'n'},
        {"singlecore", no_argument, 0, 's'},
        {"filter", required_argument, 0, 'x'},
        {"pack-nup", required_argument, 0, 'N'},
        {"unpack-nup", required_argument, 0, 'U'},
        {"edit-nup", required_argument, 0, 'E'},
        {"display", required_argument, 0, 0x108},
        {"nup-name", required_argument, 0, 0x100},
        {"nup-icon", required_argument, 0, 0x101},
        {"nup-version", required_argument, 0, 0x102},
        {"nup-publisher", required_argument, 0, 0x103},
        {"clear-nup-name", no_argument, 0, 0x104},
        {"clear-nup-icon", no_argument, 0, 0x105},
        {"clear-nup-version", no_argument, 0, 0x106},
        {"clear-nup-publisher", no_argument, 0, 0x107},
        {0, 0, 0, 0},
        // clang-format on
    };

    // Intercept single-dash Qt shortcut flags before getopt_long so they aren't parsed as
    // clustered short options (e.g. "-qlaunch" -> "-q -l -a -u nch", "-hlaunch" -> "-h ...",
    // "-setup" -> "-s ..."). Everything after an unconsumed "--" is strictly positional.
    std::vector<std::string> arg_copies;
    arg_copies.reserve(static_cast<std::size_t>(argc));
    std::vector<int> arg_orig_indices;
    arg_orig_indices.reserve(static_cast<std::size_t>(argc));
    std::vector<char*> filtered_argv;
    filtered_argv.reserve(static_cast<std::size_t>(argc) + 1);
    std::vector<int> post_dash_indices;

    const auto push_filtered = [&](int orig_index) {
        arg_copies.emplace_back(argv[orig_index] != nullptr ? argv[orig_index] : "");
        arg_orig_indices.push_back(orig_index);
        filtered_argv.push_back(arg_copies.back().data());
    };

    push_filtered(0);
    bool after_double_dash = false;
    int pending_option_args = 0;
    for (int i = 1; i < argc; ++i) {
        if (pending_option_args > 0) {
            push_filtered(i);
            --pending_option_args;
            continue;
        }
        if (argv[i] == nullptr) {
            continue;
        }
        if (after_double_dash) {
            post_dash_indices.push_back(i);
            continue;
        }
        const std::string_view token{argv[i]};
        if (token == "--") {
            after_double_dash = true;
            continue;
        }
        if (token == "-hlaunch") {
            p.launch_hlaunch = true;
            continue;
        }
        if (token == "-qlaunch") {
            p.launch_qlaunch = true;
            continue;
        }
        if (token == "-setup") {
            p.launch_setup = true;
            continue;
        }
        push_filtered(i);
        pending_option_args = OptionConsumedArgs(token, short_options, long_options);
    }

    const auto resolve_positional_index = [&](const char* ptr) -> int {
        for (std::size_t j = 0; j < arg_copies.size(); ++j) {
            if (arg_copies[j].data() == ptr) {
                return arg_orig_indices[j];
            }
        }
        return -1;
    };

    const auto set_filepath = [&](int orig_index) {
        if (orig_index < 0 || orig_index >= argc || argv[orig_index] == nullptr) {
            return;
        }
#ifdef _WIN32
        if (argv_w != nullptr && argv_w[orig_index] != nullptr) {
            p.filepath = Common::UTF16ToUTF8(argv_w[orig_index]);
            return;
        }
#endif
        p.filepath = argv[orig_index];
    };

    const int filtered_argc = static_cast<int>(filtered_argv.size());
    filtered_argv.push_back(nullptr);
    const bool posixly_correct = std::getenv("POSIXLY_CORRECT") != nullptr;

    while (true) {
        const int parsed_opt = getopt_long(filtered_argc, filtered_argv.data(),
                                           short_options.data(), long_options, &option_index);
        if (parsed_opt == -1) {
            if (posixly_correct && optind < filtered_argc) {
                set_filepath(resolve_positional_index(filtered_argv[optind]));
                ++optind;
                continue;
            }
            break;
        }
        switch (parsed_opt) {
            case 'd': {
                char* end = nullptr;
                const long port = std::strtol(optarg, &end, 10);
                if (end != optarg && *end == '\0' && port >= 1 && port <= 65535) {
                    p.override_gdb_port = u16(port);
                } else {
                    LOG_WARNING(Frontend, "Ignoring invalid --debug port '{}'", optarg);
                }
                break;
            }
            case 'c':
                p.config_path = optarg;
                break;
            case 'f':
                p.fullscreen = true;
                LOG_INFO(Frontend, "Starting in fullscreen mode...");
                break;
            case 0x109:
                p.big_picture = true;
                LOG_INFO(Frontend, "Starting in Big Picture mode...");
                break;
            case 'h':
                p.print_help = true;
                break;
            case 'g':
                p.filepath = std::string(optarg);
                break;
            case 'N':
                p.pack_nup_source = std::string(optarg);
                break;
            case 'U':
                p.unpack_nup_source = std::string(optarg);
                break;
            case 'E':
                p.edit_nup_source = std::string(optarg);
                break;
            case 0x100:
                p.edit_nup_name = std::string(optarg);
                break;
            case 0x101:
                p.edit_nup_icon = std::string(optarg);
                break;
            case 0x102:
                p.edit_nup_version = std::string(optarg);
                break;
            case 0x103:
                p.edit_nup_publisher = std::string(optarg);
                break;
            case 0x104:
                p.edit_nup_name = std::string{};
                break;
            case 0x105:
                p.edit_nup_icon = std::string{};
                break;
            case 0x106:
                p.edit_nup_version = std::string{};
                break;
            case 0x107:
                p.edit_nup_publisher = std::string{};
                break;
            case 0x108: {
                if (const auto index = EmuWindow::ParseDisplayIndex(optarg)) {
                    p.display_index = *index;
                    LOG_INFO(Frontend, "Placing the window on display {}...", *index);
                } else {
                    LOG_WARNING(Frontend, "Ignoring invalid --display value '{}'", optarg);
                }
                break;
            }
            case 'i': {
                p.input_profile = std::string(optarg);
                break;
            }
            case 'm': {
                p.use_multiplayer = true;
                const std::string str_arg(optarg);
                // regex to check if the format is nickname:password@ip:port
                // with optional :password
                const std::regex re("^([^:]+)(?::(.+))?@([^:]+)(?::([0-9]+))?$");
                if (std::regex_match(str_arg, re)) {
                    std::smatch match;
                    std::regex_search(str_arg, match, re);
                    ASSERT(match.size() == 5);
                    p.nickname = match[1];
                    p.password = match[2];
                    p.address = match[3];
                    if (!match[4].str().empty()) {
                        p.port = u16(std::strtoul(match[4].str().c_str(), nullptr, 0));
                    }
                    std::regex nickname_re("^[a-zA-Z0-9._\\- ]+$");
                    ASSERT(std::regex_match(p.nickname, nickname_re) && "Nickname is not valid. Must be 4 to 20 alphanumeric characters");
                    ASSERT(!p.address.empty() && "Address is empty");
                }
                break;
            }
            case 'p':
                if (optind < filtered_argc) {
                    p.program_args = filtered_argv[optind];
                    ++optind;
                }
                break;
            case 'u': {
                // Launch game with a specific user
                // Only an all-digit argument is an index: a name may start with a digit.
                const std::string_view argument{optarg};
                bool argument_ok = !argument.empty() && std::ranges::all_of(argument, [](char c) {
                    return isdigit(static_cast<unsigned char>(c)) != 0;
                });
                // A later -u replaces an earlier one, a name included, and a name that isn't found
                // leaves no index behind.
                p.selected_user.reset();
                p.selected_user_name.clear();
                if (argument_ok) {
                    p.selected_user = atoi(optarg);
                } else {
                    p.selected_user_name = optarg;
                    if (system == nullptr) {
                        break;
                    }
                    // try to look it up by username, only finds the first username that matches.
                    auto const user_idx = system->GetProfileManager().GetUserIndex(optarg);
                    if (user_idx != std::nullopt) {
                        p.selected_user = static_cast<int>(user_idx.value());
                    } else {
                        LOG_ERROR(Frontend, "Invalid user argument '{}'", optarg);
                        break;
                    }
                }
                if (system == nullptr) {
                    break;
                }
                if (system->GetProfileManager().UserExistsIndex(*p.selected_user)) {
                    Settings::values.current_user = s32(*p.selected_user);
                } else {
                    LOG_ERROR(Frontend, "Selected user {} doesn't exist", *p.selected_user);
                }
                break;
            }
            case 'v':
                p.print_version = true;
                break;
            case 'n':
                p.force_null_render = true;
                break;
            case 's':
                p.force_single_core = true;
                break;
            case 'x':
                p.log_filter = optarg;
                break;
        }
    }
    // qt feeds utf8 data, sdl frontend feeds raw utf16 data
    for (; optind < filtered_argc; ++optind) {
        set_filepath(resolve_positional_index(filtered_argv[optind]));
    }
    for (const int orig_index : post_dash_indices) {
        set_filepath(orig_index);
    }
    p.argv0 = argv[0] != nullptr ? argv[0] : "";
    return p;
}

std::string HelpText(std::string_view argv0) {
    return fmt::format(
        "Usage: {}"
        " [options] <filename>\n"
        "-c, --config          Load the specified configuration file\n"
        "-f, --fullscreen      Start in fullscreen mode\n"
        "--big-picture         Start in Big Picture couch/controller mode\n"
        "--display <index>     Open the window on the given display (windowed mode on native\n"
        "                      Wayland cannot be placed; the compositor picks the output)\n"
        "-g, --game            File path of the game to load\n"
        "-h, --help            Display this help and exit\n"
        "-m, --multiplayer=nick:password@address:port"
        " Nickname, password, address and port for multiplayer\n"
        "-p, --program         Pass following string as arguments to executable\n"
        "-u, --user            Select a specific user profile from 0 to 7\n"
        "-d, --debug           Run the GDB stub on a port from 1 to 65535\n"
        "-v, --version         Output version information and exit\n"
        "--pack-nup <dump> [<out.nup>]"
        " Pack a loose dump with all its updates and DLC into a NUP file and exit\n"
        "--unpack-nup <file.nup> [<out_dir>]"
        " Extract a NUP back into a loose dump and exit\n"
        "--edit-nup <file.nup> [--nup-name NAME --nup-icon PATH --nup-version VER"
        " --nup-publisher NAME --clear-nup-name --clear-nup-icon --clear-nup-version"
        " --clear-nup-publisher]"
        " Rewrite default-language NUP metadata in place and exit\n",
        argv0);
}

std::string VersionText() {
    return fmt::format("Lichii {}-{}", Common::g_scm_branch, Common::g_scm_desc);
}
} // namespace

LaunchParams ParseLaunchParams(Core::System& system, int argc, char *argv[], wchar_t *argv_w[],
                               int argc_w) noexcept {
    return Parse(&system, argc, argv, argv_w, argc_w);
}

LaunchParams ParseLaunchParams(int argc, char *argv[]) noexcept {
    return Parse(nullptr, argc, argv, nullptr, -1);
}

LaunchParams ParseLaunchParams(int argc, char *argv[], wchar_t *argv_w[], int argc_w) noexcept {
    return Parse(nullptr, argc, argv, argv_w, argc_w);
}

std::optional<std::string> LaunchInformationText(int argc, char *argv[]) {
    const int saved_opterr = opterr;
    opterr = 0;
    const auto params = Parse(nullptr, argc, argv, nullptr, -1);
    opterr = saved_opterr;
    if (!params.print_help && !params.print_version) {
        return std::nullopt;
    }
    std::string text;
    if (params.print_version) {
        text += VersionText() + "\n";
    }
    if (params.print_help) {
        text += HelpText(params.argv0);
    }
    return text;
}

void ApplyLaunchParams(LaunchParams const& lp) noexcept {
    // apply the log_filter setting
    // the logger was initialized before and doesn't pick up the filter on its own
    Common::Log::Filter filter{};
    filter.ParseFilterString(lp.log_filter.value_or(Settings::values.log_filter.GetValue()));
    Common::Log::SetGlobalFilter(filter);

    if (!lp.program_args.empty()) {
        Settings::values.program_args = lp.program_args;
    }
    if (!lp.input_profile.empty()) {
        auto& players = Settings::values.players.GetValue();
        players[0].profile_name = lp.input_profile;
    }
    if (lp.selected_user.has_value()) {
        Settings::values.current_user = std::clamp(*lp.selected_user, 0, 7);
    }
    if (lp.override_gdb_port.has_value()) {
        Settings::SetGdbStubLaunchPort(*lp.override_gdb_port);
    }
    if (lp.force_single_core) {
        Settings::values.use_multi_core = false;
    }
    if (lp.force_null_render) {
        Settings::values.renderer_backend = Settings::RendererBackend::Null;
    }

    if (lp.print_version) {
        LOG_INFO(Frontend, "{}", VersionText());
    }
    if (lp.print_help) {
        LOG_INFO(Frontend, "{}", HelpText(lp.argv0));
    }
}

}
