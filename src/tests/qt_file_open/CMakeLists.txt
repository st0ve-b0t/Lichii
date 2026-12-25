# SPDX-FileCopyrightText: Copyright 2026 Lichii contributors
# SPDX-License-Identifier: GPL-3.0-or-later

add_executable(file_open_queue_tests file_open_queue.cpp)
target_include_directories(file_open_queue_tests PRIVATE ../..)
target_link_libraries(file_open_queue_tests PRIVATE Qt6::Gui Qt6::Test)
add_test(NAME file_open_queue COMMAND file_open_queue_tests)
set_tests_properties(file_open_queue PROPERTIES ENVIRONMENT "QT_QPA_PLATFORM=offscreen")
