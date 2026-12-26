# SPDX-FileCopyrightText: Copyright 2026 Lichii Project
# SPDX-License-Identifier: GPL-3.0-or-later

add_executable(zip_extract_tests
    zip_extract.cpp
    ../../frontend_common/data_manager.cpp
    ../../frontend_common/mod_manager.cpp
    ../../qt_common/util/compress.cpp
    ../../qt_common/util/mod.cpp
)
target_include_directories(zip_extract_tests PRIVATE ../..)
target_link_libraries(zip_extract_tests PRIVATE
    common QuaZip::QuaZip ZLIB::ZLIB
    Qt6::Core Qt6::Gui Qt6::Widgets Qt6::Concurrent Qt6::Test
    ${PLATFORM_LIBRARIES}
)
add_test(NAME zip_extract COMMAND zip_extract_tests)
