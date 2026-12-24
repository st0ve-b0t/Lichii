// SPDX-FileCopyrightText: Copyright 2026 Lichii Project
// SPDX-License-Identifier: GPL-3.0-or-later

#include <atomic>
#include <filesystem>
#include <fstream>
#include <thread>
#include <vector>

#include <catch2/catch_test_macros.hpp>

#include "tests/common/temp_dir.h"
#include "video_core/gpu_trace/guest_order.h"
#include "video_core/gpu_trace/read_ahead.h"
#include "video_core/gpu_trace/sample.h"
#include "video_core/gpu_trace/thread_times.h"
#include "video_core/gpu_trace/trace_file.h"
#include "video_core/gpu_trace/written_words.h"

using namespace VideoCommon::GpuTrace;

namespace {
Record Tagged(u8 tag) {
    return {RecordType::Writes, {tag}};
}

std::vector<u8> Tags(const GuestOrder::Records& records) {
    std::vector<u8> tags;
    for (const Record& record : records) {
        tags.push_back(record.payload.at(0));
    }
    return tags;
}

GuestOrder::Records One(u8 tag) {
    GuestOrder::Records records;
    records.push_back(Tagged(tag));
    return records;
}
} // Anonymous namespace

TEST_CASE("GPU trace written words are exact and joined over pages", "[video_core][gpu_trace]") {
    WrittenWords written{16 * PageSize};
    written.Track(1);
    written.Track(2);
    CHECK(written.Empty());
    written.Note(PageSize + 6, 1); // Within word 1
    written.Note(PageSize + 0x100, 0x20);
    written.Note(2 * PageSize - 8, 16);   // Over the page's end
    written.Note(3 * PageSize, 64);       // Not tracked
    written.Note(100 * PageSize, 4);      // Outside
    written.Note(PageSize + 0x40 * 4, 0); // Nothing
    REQUIRE_FALSE(written.Empty());
    const auto ranges = written.Take();
    REQUIRE(ranges.size() == 3);
    CHECK(ranges[0].word == PageSize / 4 + 1);
    CHECK(ranges[0].words == 1);
    CHECK(ranges[1].word == PageSize / 4 + 0x40);
    CHECK(ranges[1].words == 8);
    CHECK(ranges[2].word == 2 * PageSize / 4 - 2);
    CHECK(ranges[2].words == 4);
    CHECK(written.Take().empty());

    written.Note(PageSize - 4, 2 * PageSize + 4);
    const auto whole = written.Take();
    REQUIRE(whole.size() == 1);
    CHECK(whole[0].word == PageSize / 4);
    CHECK(whole[0].words == 2 * PageSize / 4);
}

TEST_CASE("GPU trace written words lose no store noted while they are taken",
          "[video_core][gpu_trace]") {
    constexpr u32 Words = 4 * PageSize / 4;
    constexpr u32 Rounds = 200;
    std::vector<std::atomic<u32>> memory(Words);
    WrittenWords written{4 * PageSize};
    for (u64 page = 0; page < 4; ++page) {
        written.Track(page);
    }
    std::vector<u32> copy(Words);
    const auto take = [&] {
        for (const auto& range : written.Take()) {
            for (u32 i = 0; i < range.words; ++i) {
                copy[range.word + i] = memory[range.word + i].load(std::memory_order_relaxed);
            }
        }
    };
    std::atomic<u32> running{2};
    std::vector<std::jthread> threads;
    for (u32 thread = 0; thread < 2; ++thread) {
        threads.emplace_back([&, thread] {
            for (u32 round = 1; round <= Rounds; ++round) {
                for (u32 word = thread; word < Words; word += 2) {
                    memory[word].store(round, std::memory_order_relaxed);
                    written.Note(word * sizeof(u32), sizeof(u32));
                }
            }
            --running;
        });
    }
    while (running != 0) {
        take();
    }
    take();
    CHECK(copy == std::vector<u32>(Words, Rounds));
}

TEST_CASE("A guest order recording puts late commands and records in the queue's order",
          "[video_core][gpu_trace]") {
    GuestOrder order;
    // Commands 5 and 6 were queued before the recording, 7 and 8 after a write each.
    order.AddEvent(Tagged(1));
    order.Queue(7, One(70), true);
    order.AddEvent(Tagged(2));
    order.Queue(8, {}, false);
    order.AddEvent(Tagged(3));
    CHECK_FALSE(order.Known(5));
    CHECK(order.Known(7));
    order.Late(5, One(50), true);
    CHECK(order.SubmitsDone(4) == 0);
    CHECK(Tags(order.Take(4)).empty());
    order.Late(6, One(60), true);
    CHECK(order.SubmitsDone(6) == 2);
    // A map made by the command that runs.
    order.AddTo(8, Tagged(80));
    CHECK(Tags(order.Take(7)) == std::vector<u8>{50, 60, 1, 70});
    CHECK(order.SubmitsDone(7) == 3);
    CHECK(Tags(order.Take(8)) == std::vector<u8>{2, 80});
    // Events behind the last command wait for the next one.
    CHECK(Tags(order.Take(100)).empty());
    order.Queue(9, One(90), true);
    CHECK(Tags(order.Take(9)) == std::vector<u8>{3, 90});
    CHECK(order.SubmitsDone(8) == 3);
    CHECK(order.SubmitsDone(9) == 4);
    order.Clear();
    CHECK(order.SubmitsDone(9) == 0);
}

TEST_CASE("The game sample GPU trace waits, writes, submits and presents in guest order",
          "[video_core][gpu_trace]") {
    const Tests::TempDir directory{"lichii-gpu-trace-game-sample"};
    const auto path = directory / "trace.lxtrace";
    REQUIRE(WriteGameSampleTrace(path, 5, 64));
    Reader reader{path};
    REQUIRE(reader.Error().empty());
    size_t submits = 0;
    u32 presents = 0;
    size_t waits = 0;
    bool snapshot_end = false;
    auto last = RecordType::Config;
    // Read ahead with room for one record: the same records in the same order.
    ReadAhead ahead{reader, 1};
    while (const auto record = ahead.Next()) {
        switch (record->type) {
        case RecordType::SnapshotEnd:
            snapshot_end = true;
            break;
        case RecordType::Writes:
            CHECK(snapshot_end);
            CHECK(last == RecordType::GuestMark);
            break;
        case RecordType::Submit:
            CHECK(last == RecordType::Writes);
            ++submits;
            break;
        case RecordType::GuestWait:
            CHECK(record->As<GuestWaitRecord>().value + 1 == presents);
            ++waits;
            break;
        case RecordType::Present:
            CHECK(last == RecordType::GuestMark);
            CHECK(record->As<PresentRecord>().fence_count == 1);
            ++presents;
            break;
        default:
            break;
        }
        last = record->type;
    }
    CHECK(reader.Error().empty());
    CHECK(last == RecordType::End);
    CHECK(submits == 5 * 8);
    CHECK(presents == 5);
    CHECK(waits == 3);
}

TEST_CASE("The mesh sample GPU trace adds a program to the draw sample", "[video_core][gpu_trace]") {
    const Tests::TempDir directory{"lichii-gpu-trace-mesh-sample"};
    const auto writes = [&](bool mesh) {
        const auto path = directory / (mesh ? "mesh.lxtrace" : "draws.lxtrace");
        REQUIRE(WriteDrawSampleTrace(path, mesh));
        Reader reader{path};
        size_t count = 0;
        while (const auto record = reader.Next()) {
            count += record->type == RecordType::Memory ? 1 : 0;
        }
        CHECK(reader.Error().empty());
        return count;
    };
    CHECK(writes(true) == writes(false) + 1);
}

TEST_CASE("A GPU trace's stream stores its blobs again behind the snapshot",
          "[video_core][gpu_trace]") {
    const Tests::TempDir directory{"lichii-gpu-trace-split-blobs"};
    const auto path = directory / "trace.lxtrace";
    const std::vector<u8> page(PageSize, 0x5a);
    {
        Writer writer{path};
        writer.WriteMemory(0x2000, page);
        writer.Write(RecordType::SnapshotEnd, std::span<const u8>{});
        writer.WriteMemory(0x3000, page);
        writer.WriteMemory(0x4000, page);
        REQUIRE(writer.Finish());
        CHECK(writer.BytesOut() != 0);
        CHECK(writer.BytesOut() < writer.BytesIn());
    }
    Reader reader{path};
    std::vector<RecordType> types;
    while (const auto record = reader.Next()) {
        types.push_back(record->type);
    }
    CHECK(types == std::vector{RecordType::Blob, RecordType::Memory, RecordType::SnapshotEnd,
                               RecordType::Blob, RecordType::Memory, RecordType::Memory,
                               RecordType::End});
}

TEST_CASE("Thread times are summed by name", "[video_core][gpu_trace]") {
    const Tests::TempDir directory{"lichii-gpu-trace-thread-times"};
    const auto thread = [&](const char* id, const char* name, const char* schedstat) {
        std::filesystem::create_directories(directory / id);
        std::ofstream{directory / id / "comm"} << name << '\n';
        std::ofstream{directory / id / "schedstat"} << schedstat;
    };
    thread("10", "GPU", "100 7 3\n");
    thread("11", "Vulkan Worker", "20 1 1\n");
    thread("12", "Vulkan Worker", "30 2 1\n");
    thread("13", "gone", "");
    const auto times = ReadThreadTimes(directory.Path());
    REQUIRE(times.size() == 2);
    CHECK(times.at("GPU").cpu_ns == 100);
    CHECK(times.at("GPU").ready_ns == 7);
    CHECK(times.at("Vulkan Worker").cpu_ns == 50);
    CHECK(times.at("Vulkan Worker").ready_ns == 3);
}
