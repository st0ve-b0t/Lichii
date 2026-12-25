// SPDX-FileCopyrightText: Copyright 2026 Lichii Project
// SPDX-License-Identifier: GPL-3.0-or-later

#pragma once

#include <string>

namespace Core::HID {
class HIDCore;
}

namespace InputCommon {
class InputSubsystem;
}

/// Binds Player 1 to the only connected controller when its own mapping points at another one
/// and no other connected player uses that controller.
/// `last_key` holds the controller and mapping of the previous call, so nothing is repeated.
void AutoAssignController(Core::HID::HIDCore& hid_core,
                          InputCommon::InputSubsystem& input_subsystem, std::string& last_key);
