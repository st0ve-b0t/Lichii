# SPDX-FileCopyrightText: Copyright 2026 Lichii Project
# SPDX-License-Identifier: GPL-3.0-or-later

add_executable(mod_install_error_tests
    mod_install_errors.cpp
    ../../frontend_common/data_manager.cpp
    ../../frontend_common/mod_manager.cpp
    ../../qt_common/util/compress.cpp
    ../../qt_common/util/mod.cpp
)
target_include_directories(mod_install_error_tests PRIVATE ../..)
target_link_libraries(mod_install_error_tests PRIVATE
    common QuaZip::QuaZip
    Qt6::Core Qt6::Gui Qt6::Widgets Qt6::Concurrent Qt6::Test
    ${PLATFORM_LIBRARIES}
)
add_test(NAME mod_install_errors COMMAND mod_install_error_tests)
