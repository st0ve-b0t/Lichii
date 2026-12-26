# SPDX-FileCopyrightText: Copyright 2026 Lichii Project
# SPDX-License-Identifier: GPL-3.0-or-later

add_executable(qt_game_list_tests
    game_list.cpp
    ../../lichii/game/artwork_image.cpp
    ../../lichii/game/carousel.cpp
    ../../lichii/game/console_badge.cpp
    ../../lichii/game/folder_badge.cpp
    ../../lichii/game/game_card.cpp
    ../../lichii/game/game_grid.cpp
    ../../lichii/game/game_list.cpp
    ../../lichii/game/game_tree.cpp
    ../../lichii/game/search_field.cpp
    ../../lichii/spotlight/big_picture.cpp
    ../../lichii/spotlight/dialog.cpp
    ../../lichii/spotlight/file_picker.cpp
    ../../lichii/spotlight/menu.cpp
    ../../lichii/spotlight/nextendo_live.cpp
    ../../lichii/spotlight/notice.cpp
    ../../lichii/spotlight/style.cpp
    ../../lichii/spotlight/theme.cpp
    ../../lichii/spotlight/widgets.cpp
    ../../lichii/util/controller_navigation.cpp
    ../../lichii/util/icon_search.cpp
    ../../lichii/util/steamgriddb.cpp
    ../../../dist/qt_themes/lichii/spotlight.qrc
)
target_include_directories(qt_game_list_tests PRIVATE ../..)
target_link_libraries(qt_game_list_tests PRIVATE
    common core qt_common frontend_common hid_core input_common video_core Qt6::Widgets Qt6::Concurrent
    Qt6::Test SDL3::SDL3 ${PLATFORM_LIBRARIES}
)
if(UNIX AND NOT APPLE)
    target_link_libraries(qt_game_list_tests PRIVATE Qt6::DBus)
endif()
if(NOT MSVC)
    target_compile_options(qt_game_list_tests PRIVATE
        -Wno-unused-variable -Wno-missing-field-initializers)
endif()
add_test(NAME qt_game_list COMMAND qt_game_list_tests)
set_tests_properties(qt_game_list PROPERTIES ENVIRONMENT "QT_QPA_PLATFORM=offscreen")
