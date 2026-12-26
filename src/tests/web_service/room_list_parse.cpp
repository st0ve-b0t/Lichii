// SPDX-FileCopyrightText: Copyright 2026 Eden Emulator Project
// SPDX-License-Identifier: GPL-3.0-or-later

#include <catch2/catch_test_macros.hpp>

#include "web_service/announce_room_json.h"

namespace WebService {

TEST_CASE("ParseRoomListReply: a lobby reply parses into its rooms", "[web_service]") {
    const std::string reply = R"({"rooms": [{
        "externalGuid": "abc", "address": "1.2.3.4", "name": "Lobby", "owner": "host",
        "port": 24872, "preferredGameName": "Game", "preferredGameId": 42, "maxPlayers": 8,
        "netVersion": 1, "hasPassword": false, "players": []
    }]})";
    const auto rooms = ParseRoomListReply(reply);
    REQUIRE(rooms.size() == 1);
    CHECK(rooms[0].information.name == "Lobby");
    CHECK(rooms[0].information.port == 24872);
}

TEST_CASE("ParseRoomListReply: an error page yields an empty list", "[web_service]") {
    // A proxy or the API down can answer with HTML instead of JSON.
    CHECK(ParseRoomListReply("<html><body>502 Bad Gateway</body></html>").empty());
}

TEST_CASE("ParseRoomListReply: a truncated reply yields an empty list", "[web_service]") {
    CHECK(ParseRoomListReply("{\"rooms\": [{\"name\": \"Lobby\",").empty());
}

TEST_CASE("ParseRoomListReply: JSON without a rooms key yields an empty list", "[web_service]") {
    CHECK(ParseRoomListReply("{\"error\": \"maintenance\"}").empty());
}

TEST_CASE("ParseRoomListReply: an empty room list parses", "[web_service]") {
    CHECK(ParseRoomListReply("{\"rooms\": []}").empty());
}

} // namespace WebService
