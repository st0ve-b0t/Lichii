# SPDX-FileCopyrightText: Copyright 2026 Lichii Project
# SPDX-License-Identifier: GPL-3.0-or-later

add_executable(close_confirmation_tests close_confirmation.cpp)
target_include_directories(close_confirmation_tests PRIVATE ../..)
target_link_libraries(close_confirmation_tests PRIVATE Qt6::Widgets)
add_test(NAME close_confirmation COMMAND close_confirmation_tests)
set_tests_properties(close_confirmation PROPERTIES
    ENVIRONMENT "QT_QPA_PLATFORM=offscreen"
    TIMEOUT 60)
