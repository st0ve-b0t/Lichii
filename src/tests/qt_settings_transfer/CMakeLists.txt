# SPDX-FileCopyrightText: Copyright 2026 Lichii Project
# SPDX-License-Identifier: GPL-3.0-or-later

add_executable(settings_archive_tests
    settings_archive.cpp
    ../../lichii/util/settings_archive.cpp
    ../../lichii/util/settings_archive.h
)
target_include_directories(settings_archive_tests PRIVATE ../..)
target_link_libraries(settings_archive_tests PRIVATE Qt6::Core Qt6::Test QuaZip::QuaZip)
add_test(NAME settings_archive COMMAND settings_archive_tests)

add_executable(data_export_tests data_export.cpp)
target_include_directories(data_export_tests PRIVATE ../..)
target_link_libraries(data_export_tests PRIVATE
    qt_common core Qt6::Core Qt6::Gui Qt6::Widgets Qt6::Test QuaZip::QuaZip)
add_test(NAME data_export COMMAND data_export_tests)
