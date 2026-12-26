# SPDX-FileCopyrightText: Copyright 2026 Lichii Project
# SPDX-License-Identifier: GPL-3.0-or-later

cmake_minimum_required(VERSION 3.16)

if(CMAKE_SOURCE_DIR STREQUAL CMAKE_CURRENT_SOURCE_DIR)
    project(lobby_span_tests LANGUAGES CXX)
    enable_testing()
endif()

set(CMAKE_AUTOMOC ON)
find_package(Qt6 REQUIRED COMPONENTS Widgets Test)

add_executable(lobby_span_tests
    lobby_span.cpp
)
target_compile_features(lobby_span_tests PRIVATE cxx_std_20)
target_compile_definitions(lobby_span_tests PRIVATE QT_NO_CAST_FROM_ASCII QT_NO_CAST_TO_ASCII)
target_include_directories(lobby_span_tests PRIVATE ../..)
target_link_libraries(lobby_span_tests PRIVATE Qt6::Widgets Qt6::Test)

add_test(NAME lobby_span COMMAND lobby_span_tests)
set_tests_properties(lobby_span PROPERTIES ENVIRONMENT "QT_QPA_PLATFORM=offscreen")
