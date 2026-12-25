// SPDX-License-Identifier: GPL-3.0-or-later

#include <algorithm>
#include <array>
#include <initializer_list>
#include <map>
#include <optional>
#include <stdexcept>
#include <utility>
#include <vector>
#include <catch2/catch_test_macros.hpp>
#include <catch2/generators/catch_generators.hpp>

#include "shader_recompiler/backend/spirv/emit_spirv.h"
#include "shader_recompiler/frontend/ir/ir_emitter.h"
#include "shader_recompiler/frontend/maxwell/translate_program.h"
#include "shader_recompiler/host_translate_info.h"
#include "shader_recompiler/ir_opt/passes.h"
#include "shader_recompiler/profile.h"
#include "video_core/shader_handle_program.h"

namespace {
namespace IR = Shader::IR;
using IR::Opcode;
using IR::Value;

class HandleEnvironment final : public Shader::Environment {
public:
    bool integer_texture{};
    u32 format_reads{};
    u32 expected_handle{0xabc};
    std::map<std::pair<u32, u32>, u32> cbuf_values{{{0, 0}, 0xabc}};

    u64 ReadInstruction(u32) override { throw std::logic_error("Unexpected instruction read"); }
    u32 ReadCbufValue(u32 index, u32 offset) override {
        const auto it = cbuf_values.find({index, offset});
        REQUIRE(it != cbuf_values.end());
        return it->second;
    }
    Shader::TextureType ReadTextureType(u32) override { return Shader::TextureType::Color2D; }
    Shader::TexturePixelFormat ReadTexturePixelFormat(u32) override {
        return Shader::TexturePixelFormat::A8B8G8R8_UNORM;
    }
    bool IsTexturePixelFormatInteger(u32 handle) override {
        REQUIRE(handle == expected_handle);
        ++format_reads;
        return integer_texture;
    }
    u32 ReadViewportTransformState() override { return 1; }
    u32 TextureBoundBuffer() const override { return 0; }
    u32 LocalMemorySize() const override { return 0; }
    u32 SharedMemorySize() const override { return 0; }
    std::array<u32, 3> WorkgroupSize() const override { return {1, 1, 1}; }
    bool HasHLEMacroState() const override { return false; }
    std::optional<Shader::ReplaceConstant> GetReplaceConstBuffer(u32, u32) override {
        return std::nullopt;
    }
    void Dump(u64, u64) override {}
};

struct HandleProgram {
    Shader::ObjectPool<IR::Inst> pool{256};
    IR::Block block{pool};
    IR::Block left{pool};
    IR::Block right{pool};
    IR::Block merge{pool};
    IR::Block* insertion_block{&block};
    IR::Program program;
    HandleEnvironment env;
    bool handle_table_arrays{true};
    std::optional<u32> sampled_image_limit;
    /// In a loop, whether the handle is c2[0x10] on entry instead of undefined, and the element of
    /// a 64-bit constant buffer read the latch's is instead of a 32-bit read
    bool entry_handle{};
    std::optional<u32> pair_element;

    HandleProgram() {
        program.stage = Shader::Stage::Fragment;
        program.blocks = {&block};
        program.post_order_blocks = {&block};
    }

    Value Emit(Opcode opcode, std::initializer_list<Value> args = {}) {
        insertion_block->AppendNewInst(opcode, args);
        return Value{&insertion_block->back()};
    }

    Value Storage(u32 offset) {
        return Emit(Opcode::LoadStorage32, {Value{0U}, Value{offset}});
    }

    Value Add(Value lhs, Value rhs) {
        return Emit(Opcode::IAdd32, {lhs, rhs});
    }

    Value Phi(Value first, Value second) {
        block.AddBranch(&left);
        block.AddBranch(&right);
        left.AddBranch(&merge);
        right.AddBranch(&merge);
        program.blocks = {&block, &left, &right, &merge};
        program.post_order_blocks = {&merge, &right, &left, &block};
        insertion_block = &merge;
        const Value value{Emit(Opcode::Phi)};
        value.Inst()->SetFlags(IR::Type::U32);
        value.Inst()->AddPhiOperand(&left, first);
        value.Inst()->AddPhiOperand(&right, second);
        return value;
    }

    /// The handle a loop starts with, and the one its latch reads from c2 at base plus index
    Value LoopEntryHandle() {
        if (!entry_handle) {
            return Emit(Opcode::UndefU32);
        }
        env.cbuf_values.insert({{2, 0x10}, 0xabc});
        return Emit(Opcode::GetCbufU32, {Value{2U}, Value{0x10U}});
    }
    Value LoopNextHandle(Value index, u32 base) {
        const Value offset{Add(index, Value{base})};
        if (!pair_element) {
            return Emit(Opcode::GetCbufU32, {Value{2U}, offset});
        }
        env.cbuf_values.insert({{2, base + 4}, 0xabc});
        return Emit(Opcode::CompositeExtractU32x2,
                    {Emit(Opcode::GetCbufU32x2, {Value{2U}, offset}), Value{*pair_element}});
    }

    IR::Inst& Sample(Value handle, Shader::TextureType type = Shader::TextureType::Color2D) {
        IR::IREmitter ir{*insertion_block};
        IR::TextureInstInfo flags{};
        flags.type.Assign(type);
        return *ir.ImageSampleExplicitLod(handle,
                                         ir.CompositeConstruct(ir.Imm32(0.0f), ir.Imm32(0.0f)),
                                         ir.Imm32(0.0f), {}, flags).Inst();
    }

    void Run() {
        Shader::HostTranslateInfo host;
        host.support_handle_table_arrays = handle_table_arrays;
        host.ApplyDescriptorLimitPolicy();
        if (sampled_image_limit) {
            host.max_per_stage_descriptor_sampled_images = *sampled_image_limit;
        }
        Shader::Optimization::TexturePass(env, program, host);
    }

    const Shader::TextureDescriptor& Descriptor(const IR::Inst& sample) const {
        REQUIRE(sample.GetOpcode() == Opcode::ImageSampleExplicitLod);
        const u32 index{sample.Flags<IR::TextureInstInfo>().descriptor_index};
        REQUIRE(index < program.info.texture_descriptors.size());
        return program.info.texture_descriptors[index];
    }

    u32 Evaluate(const IR::Inst& sample, u32 first = 0x1234, u32 second = 0x50) const {
        const u32 index{Descriptor(sample).handle_program};
        REQUIRE(index < program.info.handle_programs.size());
        const auto result{Shader::EvaluateHandleProgram(
            program.info.handle_programs[index],
            [](u32, u32) -> u32 { throw std::logic_error("Unexpected evaluator cbuf read"); },
            [=](u32 binding, u32 offset) {
                REQUIRE(binding == 0);
                REQUIRE((offset == 0 || offset == 4));
                return offset == 0 ? first : second;
            })};
        REQUIRE(result.has_value());
        return *result;
    }
};
}

TEST_CASE("Sampled descriptors distinguish static and computed handles",
          "[video_core][texture_handles]") {
    HandleProgram shader;
    auto& first{shader.Sample(shader.Storage(0))};
    auto& second{shader.Sample(shader.Storage(4))};
    auto& repeated{shader.Sample(shader.Storage(0))};
    auto& fixed{shader.Sample(shader.Emit(Opcode::GetCbufU32, {Value{0U}, Value{0U}}))};
    shader.Run();

    CHECK(shader.program.info.handle_programs.size() == 2);
    CHECK(shader.program.info.texture_descriptors.size() == 3);
    CHECK(shader.Descriptor(first).handle_program != shader.Descriptor(second).handle_program);
    CHECK(shader.Descriptor(first).handle_program == shader.Descriptor(repeated).handle_program);
    CHECK(shader.Descriptor(fixed).handle_program == ~0U);
    CHECK(first.Flags<IR::TextureInstInfo>().descriptor_index ==
          repeated.Flags<IR::TextureInstInfo>().descriptor_index);
    CHECK(first.Flags<IR::TextureInstInfo>().descriptor_index !=
          fixed.Flags<IR::TextureInstInfo>().descriptor_index);
    CHECK(shader.Evaluate(first) == 0x1234);
    CHECK(shader.Evaluate(second) == 0x50);
    CHECK(shader.Evaluate(repeated, 0x5678) == 0x5678);
}

TEST_CASE("Computed handles do not share the static texture format cache",
          "[video_core][texture_handles]") {
    for (const bool dynamic_first : {false, true}) {
        CAPTURE(dynamic_first);
        HandleProgram shader;
        shader.env.integer_texture = true;
        const Value dynamic{shader.Storage(0)};
        const Value fixed{shader.Emit(Opcode::GetCbufU32, {Value{0U}, Value{0U}})};
        auto& first{shader.Sample(dynamic_first ? dynamic : fixed)};
        auto& second{shader.Sample(dynamic_first ? fixed : dynamic)};
        auto& third{shader.Sample(fixed)};
        shader.Run();

        const auto& static_sample{dynamic_first ? second : first};
        const auto& dynamic_sample{dynamic_first ? first : second};
        CHECK(shader.program.info.texture_descriptors.size() == 2);
        CHECK(static_sample.Flags<IR::TextureInstInfo>().is_integer == 1);
        CHECK(third.Flags<IR::TextureInstInfo>().is_integer == 1);
        CHECK(dynamic_sample.Flags<IR::TextureInstInfo>().is_integer == 0);
        CHECK(shader.Descriptor(static_sample).is_integer);
        CHECK_FALSE(shader.Descriptor(dynamic_sample).is_integer);
        CHECK(shader.env.format_reads == 1);
    }
}

TEST_CASE("A sampled handle keeps a storage-indexed cbuf texture with its sampler",
          "[video_core][texture_handles]") {
    for (const bool sampler_first : {false, true}) {
        HandleProgram shader;
        shader.env.cbuf_values = {{{6, 0}, 0x123}, {{2, 0x570}, 0x24000000}};
        shader.env.expected_handle = 0x24000123;
        const Value offset{shader.Emit(Opcode::ShiftLeftLogical32, {shader.Storage(0), Value{4U}})};
        const Value texture{shader.Emit(Opcode::GetCbufU32, {Value{6U}, offset})};
        const Value sampler{shader.Emit(Opcode::GetCbufU32, {Value{2U}, Value{0x570U}})};
        auto& sample{shader.Sample(shader.Emit(Opcode::BitwiseOr32,
                                              {sampler_first ? sampler : texture,
                                               sampler_first ? texture : sampler}))};
        shader.Run();
        const auto& descriptor = shader.Descriptor(sample);
        CHECK(descriptor.handle_program == ~0U);
        CHECK(descriptor.count > 1);
        CHECK(descriptor.size_shift == 4);
        CHECK(descriptor.cbuf_index == 6);
        CHECK(descriptor.cbuf_offset == 0);
        CHECK(descriptor.has_secondary);
        CHECK(descriptor.secondary_cbuf_index == 2);
        CHECK(descriptor.secondary_cbuf_offset == 0x570);
        CHECK(shader.program.info.handle_programs.empty());
        REQUIRE_FALSE(sample.Arg(0).IsEmpty());
        const auto* selection = sample.Arg(0).InstRecursive();
        REQUIRE(selection->GetOpcode() == Opcode::UMin32);
        const auto* index = selection->Arg(0).InstRecursive();
        REQUIRE(index->GetOpcode() == Opcode::ShiftRightLogical32);
        CHECK(index->Arg(0).Resolve() == offset.Resolve());
        CHECK(index->Arg(1).U32() == 4);
    }
}

TEST_CASE("Combining static cbuf handles keeps the static descriptor path",
          "[video_core][texture_handles]") {
    HandleProgram shader;
    const Value texture{shader.Emit(Opcode::GetCbufU32, {Value{0U}, Value{0U}})};
    const Value sampler{shader.Emit(Opcode::GetCbufU32, {Value{0U}, Value{0U}})};
    auto& sample{shader.Sample(shader.Emit(Opcode::BitwiseOr32, {texture, sampler}))};
    shader.Run();
    CHECK(shader.Descriptor(sample).handle_program == ~0U);
    CHECK(shader.Descriptor(sample).has_secondary);
    CHECK(shader.program.info.handle_programs.empty());
}

TEST_CASE("Texture arrays reserve the final static and buffer resources",
          "[video_core][texture_handles]") {
    for (const u32 arrays : {1U, 2U}) {
        HandleProgram shader;
        const Value offset{shader.Emit(Opcode::ShiftLeftLogical32, {shader.Storage(0), Value{4U}})};
        auto& sample{shader.Sample(shader.Emit(Opcode::GetCbufU32, {Value{0U}, offset}))};
        shader.Run();
        auto& info = shader.program.info;
        const auto descriptor = info.texture_descriptors.front();
        // Other textures: descriptors equal to one another would be one after a cut.
        for (u32 i = 1; i < arrays; ++i) {
            auto other = descriptor;
            other.cbuf_offset = 0x100 * i;
            info.texture_descriptors.push_back(other);
        }
        for (u32 i = 0; i < 3; ++i) {
            auto fixed = descriptor;
            fixed.count = 1;
            fixed.is_descriptor_array = false;
            fixed.cbuf_offset = 0x400 + 8 * i;
            info.texture_descriptors.push_back(fixed);
        }
        for (u32 i = 0; i < 5; ++i) {
            info.constant_buffer_descriptors.push_back({.index = i, .count = 1});
        }
        for (u32 i = 0; i < 2; ++i) {
            info.storage_buffers_descriptors.push_back({.count = 1});
        }
        Shader::HostTranslateInfo host;
        host.ApplyDescriptorLimitPolicy();
        host.max_per_stage_resources = 16;
        host.max_per_stage_descriptor_sampled_images = 16;
        host.max_descriptor_set_sampled_images = 16;
        Shader::Optimization::LimitSampledTextureArrays(shader.program, host);
        for (u32 i = 0; i < arrays; ++i) {
            CHECK(info.texture_descriptors[i].count == 6 / arrays);
        }
        CHECK(Shader::NumDescriptors(info.texture_descriptors) == 9);
        CHECK(sample.Arg(0).InstRecursive()->Arg(1).U32() == 6 / arrays - 1);
        if (arrays == 2) {
            info.texture_descriptors[0].count = 2;
            info.texture_descriptors[1].count = 12;
            host.max_per_stage_resources = 24;
            host.max_per_stage_descriptor_sampled_images = 24;
            host.max_descriptor_set_sampled_images = 24;
            Shader::Optimization::LimitSampledTextureArrays(shader.program, host);
            CHECK(info.texture_descriptors[0].count == 2);
            CHECK(info.texture_descriptors[1].count == 12);
        }
        host.max_per_stage_resources = 10;
        REQUIRE_THROWS(Shader::Optimization::LimitSampledTextureArrays(shader.program, host));
    }
}

TEST_CASE("Texture arrays fit the sampler limits of their stage and pipeline",
          "[video_core][texture_handles]") {
    std::array<HandleProgram, 2> stages;
    std::array<IR::Inst*, 2> samples{};
    for (size_t i = 0; i < stages.size(); ++i) {
        HandleProgram& shader{stages[i]};
        const Value offset{shader.Emit(Opcode::ShiftLeftLogical32, {shader.Storage(0), Value{4U}})};
        samples[i] = &shader.Sample(shader.Emit(Opcode::GetCbufU32, {Value{0U}, offset}));
        shader.Run();
        REQUIRE(shader.program.info.texture_descriptors.front().count > 16);
    }
    auto& first = stages[0].program.info;
    auto& second = stages[1].program.info;
    // Texel buffers take sampled images, not samplers.
    for (u32 i = 0; i < 4; ++i) {
        first.texture_buffer_descriptors.push_back({.count = 1});
    }
    Shader::HostTranslateInfo host;
    host.ApplyDescriptorLimitPolicy();
    host.max_per_stage_descriptor_sampled_images = 12;
    host.max_per_stage_descriptor_samplers = 8;
    Shader::Optimization::LimitSampledTextureArrays(stages[0].program, host);
    CHECK(first.texture_descriptors.front().count == 8);
    CHECK(samples[0]->Arg(0).InstRecursive()->Arg(1).U32() == 7);

    // The descriptor set limits count the textures of both stages.
    for (const u32 offset : {0x100U, 0x108U}) {
        auto fixed = second.texture_descriptors.front();
        fixed.count = 1;
        fixed.is_descriptor_array = false;
        fixed.cbuf_offset = offset;
        second.texture_descriptors.push_back(fixed);
    }
    host.max_descriptor_set_samplers = 20;
    const std::array programs{&stages[0].program, &stages[1].program};
    Shader::Optimization::LimitPipelineSampledTextureArrays(programs, host);
    CHECK(first.texture_descriptors.front().count == 8);
    CHECK(samples[0]->Arg(0).InstRecursive()->Arg(1).U32() == 7);
    CHECK(second.texture_descriptors.front().count == 9);
    CHECK(samples[1]->Arg(0).InstRecursive()->Arg(1).U32() == 8);

    host.max_descriptor_set_samplers = 3;
    REQUIRE_THROWS(Shader::Optimization::LimitPipelineSampledTextureArrays(programs, host));
}

TEST_CASE("Texture arrays a cap cut to one element still count as arrays",
          "[video_core][texture_handles]") {
    // With one sampler a stage, the pass cuts the array to one element before it has the other
    // textures of the stage. The limits of the stage and of the pipeline still count it.
    Shader::HostTranslateInfo host;
    host.ApplyDescriptorLimitPolicy();
    host.max_per_stage_descriptor_samplers = 1;
    std::array<HandleProgram, 2> stages;
    HandleProgram& shader{stages[0]};
    const Value offset{shader.Emit(Opcode::ShiftLeftLogical32, {shader.Storage(0), Value{4U}})};
    auto& sample{shader.Sample(shader.Emit(Opcode::GetCbufU32, {Value{0U}, offset}))};
    Shader::Optimization::TexturePass(shader.env, shader.program, host);
    auto& info{shader.program.info};
    REQUIRE(info.texture_descriptors.size() == 1);
    const auto array{info.texture_descriptors.front()};
    CHECK(array.count == 1);
    CHECK(array.is_descriptor_array);
    CHECK(sample.Arg(0).IsEmpty());
    CHECK_NOTHROW(Shader::Optimization::LimitSampledTextureArrays(shader.program, host));

    // With a texture of another stage, the pipeline exceeds a set of one sampler.
    auto single{array};
    single.is_descriptor_array = false;
    single.cbuf_offset = 0x100;
    stages[1].program.info.texture_descriptors.push_back(single);
    host.max_descriptor_set_samplers = 1;
    const std::array programs{&stages[0].program, &stages[1].program};
    REQUIRE_THROWS(Shader::Optimization::LimitPipelineSampledTextureArrays(programs, host));

    // With one of its own, the stage exceeds its limit.
    info.texture_descriptors.push_back(single);
    REQUIRE_THROWS(Shader::Optimization::LimitSampledTextureArrays(shader.program, host));
    // A stage reading its textures on their own is left as the guest has it.
    info.texture_descriptors.front().is_descriptor_array = false;
    CHECK_NOTHROW(Shader::Optimization::LimitSampledTextureArrays(shader.program, host));
}

TEST_CASE("A texture array indexed by a found bit has 32 elements",
          "[video_core][texture_handles]") {
    for (const bool shift : {false, true}) {
        CAPTURE(shift);
        HandleProgram shader;
        shader.env.cbuf_values = {{{14, 0x300}, 0xabc}};
        const Value msb{shader.Emit(Opcode::FindUMsb32, {shader.Storage(0)})};
        const Value index{
            shift ? shader.Emit(Opcode::SelectU32,
                                {shader.Emit(Opcode::IEqual, {msb, Value{~0U}}), msb,
                                 shader.Emit(Opcode::BitwiseXor32, {msb, Value{31U}})})
                  : msb};
        const Value offset{shader.Emit(Opcode::ShiftLeftLogical32, {index, Value{3U}})};
        auto& sample{shader.Sample(
            shader.Emit(Opcode::GetCbufU32, {Value{14U}, shader.Add(offset, Value{0x300U})}))};
        shader.Run();
        const auto& descriptor = shader.Descriptor(sample);
        CHECK(descriptor.handle_program == ~0U);
        CHECK(descriptor.count == 32);
        CHECK(descriptor.size_shift == 3);
        CHECK(descriptor.cbuf_index == 14);
        CHECK(descriptor.cbuf_offset == 0x300);
        REQUIRE(sample.Arg(0).InstRecursive()->GetOpcode() == Opcode::UMin32);
        CHECK(sample.Arg(0).InstRecursive()->Arg(1).U32() == 31);
    }
    HandleProgram shader;
    shader.env.cbuf_values = {{{14, 0x300}, 0xabc}};
    const Value offset{shader.Emit(Opcode::ShiftLeftLogical32, {shader.Storage(0), Value{3U}})};
    auto& sample{shader.Sample(
        shader.Emit(Opcode::GetCbufU32, {Value{14U}, shader.Add(offset, Value{0x300U})}))};
    shader.Run();
    CHECK(shader.Descriptor(sample).count > 32);
}

TEST_CASE("Texture descriptors a cap makes equal share one binding",
          "[video_core][texture_handles]") {
    // An array of the textures at c0[0] and the texture at c0[0] read on its own: cut to one
    // element, the array is that texture.
    HandleProgram shader;
    const Value offset{shader.Emit(Opcode::ShiftLeftLogical32, {shader.Storage(0), Value{4U}})};
    auto& indexed{shader.Sample(shader.Emit(Opcode::GetCbufU32, {Value{0U}, offset}))};
    auto& single{shader.Sample(shader.Emit(Opcode::GetCbufU32, {Value{0U}, Value{0U}}))};
    shader.Run();
    auto& info{shader.program.info};
    REQUIRE(info.texture_descriptors.size() == 2);
    REQUIRE(info.texture_descriptors[0].size_shift != info.texture_descriptors[1].size_shift);
    // The rescaling pass's test of the second descriptor.
    auto& scaled{*shader.Emit(Opcode::IsTextureScaled, {Value{1U}}).Inst()};

    Shader::HostTranslateInfo host;
    host.ApplyDescriptorLimitPolicy();
    host.max_per_stage_descriptor_samplers = 1;
    Shader::Optimization::LimitSampledTextureArrays(shader.program, host);
    REQUIRE(info.texture_descriptors.size() == 1);
    CHECK(info.texture_descriptors[0].count == 1);
    CHECK(info.texture_descriptors[0].is_descriptor_array);
    const auto index = [](const IR::Inst& inst) -> u32 {
        return inst.Flags<IR::TextureInstInfo>().descriptor_index;
    };
    CHECK(index(indexed) == 0);
    CHECK(index(single) == 0);
    CHECK(indexed.Arg(0).IsEmpty());
    CHECK(scaled.Arg(0).U32() == 0);
}

TEST_CASE("Failed Phi handle subtrees discard their cached values",
          "[video_core][texture_handles]") {
    for (const bool nested : {false, true}) {
        for (const bool retained_slot : {false, true}) {
            CAPTURE(nested, retained_slot);
            HandleProgram shader;
            const Value shared{shader.Storage(0)};
            const Value retained{shader.Storage(4)};
            const Value unsupported{shader.Emit(Opcode::GetRegister, {Value{IR::Reg::R0}})};
            const Value subtree{nested ? shader.Add(shared, retained) : shared};
            const Value failed{shader.Add(subtree, unsupported)};
            Value fallback{shader.Add(subtree, Value{7U})};
            if (retained_slot) {
                fallback = shader.Add(fallback, retained);
            }
            Value handle{shader.Phi(failed, fallback)};
            if (retained_slot) {
                handle = shader.Add(retained, handle);
            }
            auto& sample{shader.Sample(handle)};
            shader.Run();

            REQUIRE(shader.program.info.handle_programs.size() == 1);
            CHECK(shader.Evaluate(sample) ==
                  0x1234U + 7U + (nested ? 0x50U : 0U) + (retained_slot ? 2U * 0x50U : 0U));
            CHECK(shader.Evaluate(sample, 0x5678, 0x90) ==
                  0x5678U + 7U + (nested ? 0x90U : 0U) + (retained_slot ? 2U * 0x90U : 0U));
        }
    }
}

namespace {
struct HandleTestMemory {
    std::map<GPUVAddr, u32> words;
    template <typename T>
    T Read(GPUVAddr address) const {
        const auto word = [&](GPUVAddr at) -> u64 {
            const auto it = words.find(at);
            return it != words.end() ? it->second : 0U;
        };
        if constexpr (sizeof(T) == 8) {
            return static_cast<T>(word(address) | (word(address + 4) << 32));
        } else {
            return static_cast<T>(word(address));
        }
    }
};
} // namespace

TEST_CASE("Handle tables are read for every element at once", "[video_core][texture_handles]") {
    constexpr GPUVAddr cbuf = 0x1000;
    HandleTestMemory memory;
    memory.words[cbuf + 0x10] = 0x2000; // the storage buffer address
    memory.words[cbuf + 0x14] = 0;
    memory.words[cbuf + 0x20] = 0x60; // the table entry size
    for (u32 element = 0; element < 4; ++element) {
        memory.words[0x2000 + 0x10 + element * 0x60] = 0x100 + element;
    }
    Shader::Info info;
    info.storage_buffers_descriptors.push_back(
        {.cbuf_index = 0, .cbuf_offset = 0x10, .count = 1, .is_written = false});
    using Op = Shader::HandleOp;
    // The word at Index * cbuf0[0x20] + 0x10 of the storage buffer.
    info.handle_programs.push_back({static_cast<u32>(Op::Index), static_cast<u32>(Op::Cbuf), 0U,
                                    0x20U, static_cast<u32>(Op::Mul),
                                    static_cast<u32>(Op::Immediate), 0x10U,
                                    static_cast<u32>(Op::Add), static_cast<u32>(Op::Storage), 0U});
    u32 cbuf_reads{};
    const auto cbuf_address = [&cbuf_reads](u32 index) -> GPUVAddr {
        ++cbuf_reads;
        return index == 0 ? cbuf : 0;
    };
    std::vector<u32> handles;
    VideoCommon::EvaluateTextureHandles(info, 0, memory, cbuf_address, 0, 4,
                                        [&handles](u32 element, u32 handle) {
                                            CHECK(element == handles.size());
                                            handles.push_back(handle);
                                        });
    CHECK(handles == std::vector<u32>{0x100, 0x101, 0x102, 0x103});
    // The entry size and the storage buffer address, once each for all the elements.
    CHECK(cbuf_reads == 2);
    for (u32 element = 0; element < 4; ++element) {
        CHECK(VideoCommon::EvaluateTextureHandle(info, 0, memory, cbuf_address, 0, element) ==
              0x100 + element);
    }
}

TEST_CASE("Handle tables read storage buffers past binding 31 from their own base",
          "[video_core][texture_handles]") {
    // Native programs bind up to Info::MAX_SSBOS storage buffers (Ocarina of Time binds 37).
    // Each buffer's base is read once for all the elements, tracked by a mask of the bindings
    // read so far. With 32 bits, binding 33 took binding 1's bit and read no base.
    constexpr GPUVAddr cbuf = 0x1000;
    HandleTestMemory memory;
    Shader::Info info;
    for (u32 binding = 0; binding < 34; ++binding) {
        info.storage_buffers_descriptors.push_back(
            {.cbuf_index = 0, .cbuf_offset = 0x10 * binding, .count = 1, .is_written = false});
        memory.words[cbuf + 0x10 * binding] = 0x10000 + 0x100 * binding; // the buffer address
        memory.words[cbuf + 0x10 * binding + 4] = 0;
        memory.words[0x10000 + 0x100 * binding] = binding; // the word each buffer holds
    }
    using Op = Shader::HandleOp;
    // Binding 1's first word plus binding 33's.
    info.handle_programs.push_back({static_cast<u32>(Op::Immediate), 0U,
                                    static_cast<u32>(Op::Storage), 1U,
                                    static_cast<u32>(Op::Immediate), 0U,
                                    static_cast<u32>(Op::Storage), 33U, static_cast<u32>(Op::Add)});
    const auto cbuf_address = [](u32 index) -> GPUVAddr { return index == 0 ? cbuf : 0; };
    std::vector<u32> handles;
    VideoCommon::EvaluateTextureHandles(info, 0, memory, cbuf_address, 0, 2,
                                        [&handles](u32, u32 handle) { handles.push_back(handle); });
    CHECK(handles == std::vector<u32>{34, 34});
    CHECK(VideoCommon::EvaluateTextureHandle(info, 0, memory, cbuf_address, 0) == 34U);
}

namespace {
// A light loop's shadow map handle: each invocation reads a light index from its own list, at an
// address only it knows, then the handle of that light from a table of 96-byte entries.
struct LightTable {
    Value light;
    Value handle;

    explicit LightTable(HandleProgram& shader) {
        const Value list_offset{shader.Emit(Opcode::GetRegister, {Value{IR::Reg::R0}})};
        light = shader.Emit(Opcode::LoadStorage32, {Value{0U}, list_offset});
        const Value entry{shader.Emit(Opcode::IMul32, {light, Value{96U}})};
        const Value handle_offset{shader.Add(entry, Value{16U})};
        handle = shader.Emit(Opcode::LoadStorage32, {Value{1U}, handle_offset});
    }
};

u32 EvaluateTableElement(const HandleProgram& shader, const Shader::TextureDescriptor& descriptor,
                         u32 element) {
    REQUIRE(descriptor.handle_program < shader.program.info.handle_programs.size());
    const auto result{Shader::EvaluateHandleProgram(
        shader.program.info.handle_programs[descriptor.handle_program],
        [](u32, u32) -> u32 { throw std::logic_error("Unexpected evaluator cbuf read"); },
        [](u32 binding, u32 offset) -> u32 {
            REQUIRE(binding == 1);
            return 0x1000 + offset;
        },
        element)};
    REQUIRE(result.has_value());
    return *result;
}
} // namespace

TEST_CASE("A handle read from a table at a per-invocation index is a descriptor array",
          "[video_core][texture_handles]") {
    HandleProgram shader;
    const LightTable table{shader};
    auto& first{shader.Sample(table.handle)};
    auto& second{shader.Sample(table.handle)};
    shader.Run();

    REQUIRE(shader.program.info.texture_descriptors.size() == 1);
    const auto& descriptor{shader.Descriptor(first)};
    CHECK(descriptor.count == 64);
    CHECK(descriptor.size_shift == 0);
    // Element k holds the handle of table entry k.
    for (const u32 element : {0U, 1U, 63U}) {
        CHECK(EvaluateTableElement(shader, descriptor, element) == 0x1000 + element * 96 + 16);
    }
    // Each instruction indexes the array with the light index it read, clamped to the array.
    for (const IR::Inst* const sample : {&first, &second}) {
        REQUIRE_FALSE(sample->Arg(0).IsEmpty());
        const IR::Inst* const selection{sample->Arg(0).InstRecursive()};
        REQUIRE(selection->GetOpcode() == Opcode::UMin32);
        CHECK(selection->Arg(0).Resolve() == table.light.Resolve());
        CHECK(selection->Arg(1).U32() == 63);
    }
}

TEST_CASE("A table index not defined where the texture is read takes the first element",
          "[video_core][texture_handles]") {
    HandleProgram shader;
    shader.insertion_block = &shader.left;
    const LightTable table{shader};
    shader.insertion_block = &shader.right;
    const Value other{shader.Emit(Opcode::GetRegister, {Value{IR::Reg::R1}})};
    auto& sample{shader.Sample(shader.Phi(table.handle, other))};
    shader.Run();

    const auto& descriptor{shader.Descriptor(sample)};
    CHECK(descriptor.count == 1);
    CHECK(EvaluateTableElement(shader, descriptor, 0) == 0x1000 + 16);
    CHECK(sample.Arg(0).IsEmpty());
}

namespace {
// The blocks of a HandleProgram as a loop: block -> left -> right -> left, left -> merge.
void MakeLoop(HandleProgram& shader) {
    shader.block.AddBranch(&shader.left);
    shader.left.AddBranch(&shader.right);
    shader.left.AddBranch(&shader.merge);
    shader.right.AddBranch(&shader.left);
    shader.program.blocks = {&shader.block, &shader.left, &shader.right, &shader.merge};
    shader.program.post_order_blocks = {&shader.right, &shader.merge, &shader.left, &shader.block};
}

// A handle the loop carries: a Phi in its header (left), used there by the instruction use emits,
// of no value on entry and of the constant buffer word its latch (right) reads at base plus an
// index (a register, or a storage buffer word), after that instruction.
template <typename Use>
IR::Inst& UseLoopCarriedHandle(HandleProgram& shader, u32 base, bool storage_index, Use&& use) {
    MakeLoop(shader);
    shader.env.cbuf_values = {{{2, base}, 0xabc}};
    const Value first{shader.LoopEntryHandle()};
    shader.insertion_block = &shader.left;
    const Value handle{shader.Emit(Opcode::Phi)};
    handle.Inst()->SetFlags(IR::Type::U32);
    IR::Inst& user{use(handle)};
    shader.insertion_block = &shader.right;
    const Value index{storage_index ? shader.Storage(0)
                                    : shader.Emit(Opcode::GetRegister, {Value{IR::Reg::R0}})};
    const Value next{shader.LoopNextHandle(index, base)};
    handle.Inst()->AddPhiOperand(&shader.block, first);
    handle.Inst()->AddPhiOperand(&shader.right, next);
    return user;
}

IR::Inst& SampleLoopCarriedHandle(HandleProgram& shader, u32 base, bool storage_index = false) {
    return UseLoopCarriedHandle(shader, base, storage_index,
                                [&](Value handle) -> IR::Inst& { return shader.Sample(handle); });
}

constexpr std::array IMAGE_ATOMICS{
    Opcode::BindlessImageAtomicIAdd32,     Opcode::BindlessImageAtomicSMin32,
    Opcode::BindlessImageAtomicUMin32,     Opcode::BindlessImageAtomicSMax32,
    Opcode::BindlessImageAtomicUMax32,     Opcode::BindlessImageAtomicInc32,
    Opcode::BindlessImageAtomicDec32,      Opcode::BindlessImageAtomicAnd32,
    Opcode::BindlessImageAtomicOr32,       Opcode::BindlessImageAtomicXor32,
    Opcode::BindlessImageAtomicExchange32,
};

// A storage image instruction (BindlessImageRead, BindlessImageWrite or an atomic) on handle.
IR::Inst& AccessImage(HandleProgram& shader, Opcode opcode, Value handle,
                      Shader::TextureType type = Shader::TextureType::Color2D) {
    IR::IREmitter ir{*shader.insertion_block};
    const Value coords{type == Shader::TextureType::Buffer
                           ? Value{ir.Imm32(0)}
                           : ir.CompositeConstruct(ir.Imm32(0), ir.Imm32(0))};
    Value access;
    if (opcode == Opcode::BindlessImageRead) {
        access = shader.Emit(opcode, {handle, coords});
    } else if (opcode == Opcode::BindlessImageWrite) {
        const Value color{
            ir.CompositeConstruct(ir.Imm32(1), ir.Imm32(2), ir.Imm32(3), ir.Imm32(4))};
        access = shader.Emit(opcode, {handle, coords, color});
    } else {
        access = shader.Emit(opcode, {handle, coords, Value{1U}});
    }
    IR::TextureInstInfo flags{};
    flags.type.Assign(type);
    flags.image_format.Assign(Shader::ImageFormat::R32_UINT);
    access.Inst()->SetFlags(flags);
    return *access.Inst();
}
} // namespace

namespace {
// The SPIR-V of a do-while loop: entry -> header -> latch -> header, latch -> exit. The handle is a
// Phi of the header, which holds the instruction use emits; the latch reads the next handle at an
// index it reads from another constant buffer word, or that only each invocation knows, after the
// instructions latch_use emits.
template <typename Use, typename LatchUse>
std::vector<u32> EmitDoWhileLoop(HandleProgram& shader, bool invocation_index, Use&& use,
                                 LatchUse&& latch_use) {
    using NodeType = IR::AbstractSyntaxNode::Type;
    IR::Block& entry{shader.block};
    IR::Block& header{shader.left};
    IR::Block& latch{shader.right};
    IR::Block& exit{shader.merge};
    entry.AddBranch(&header);
    header.AddBranch(&latch);
    latch.AddBranch(&header);
    latch.AddBranch(&exit);
    shader.program.blocks = {&entry, &header, &latch, &exit};
    shader.program.post_order_blocks = {&exit, &latch, &header, &entry};
    shader.program.syntax_list = {
        {{.block = &entry}, NodeType::Block},
        {{.block = &header}, NodeType::Block},
        {{.loop{&latch, &latch, &exit}}, NodeType::Loop},
        {{.block = &latch}, NodeType::Block},
        {{.repeat{IR::U1{Value{false}}, &header, &exit}}, NodeType::Repeat},
        {{.block = &exit}, NodeType::Block},
        {{}, NodeType::Return},
    };
    shader.env.cbuf_values = {{{1, 0}, 0}, {{2, 160}, 0xabc}, {{2, 0x100}, 0xabc}};
    const Value first{shader.LoopEntryHandle()};
    shader.insertion_block = &header;
    const Value handle{shader.Emit(Opcode::Phi)};
    handle.Inst()->SetFlags(IR::Type::U32);
    use(handle);
    shader.insertion_block = &latch;
    latch_use();
    const Value index{invocation_index ? shader.Emit(Opcode::SampleId)
                                       : shader.Emit(Opcode::GetCbufU32, {Value{1U}, Value{0U}})};
    const Value next{shader.LoopNextHandle(index, 160)};
    handle.Inst()->AddPhiOperand(&entry, first);
    handle.Inst()->AddPhiOperand(&latch, next);
    shader.Run();
    Shader::Optimization::CollectShaderInfoPass(shader.env, shader.program);
    Shader::Profile profile{};
    profile.supported_spirv = 0x00010300;
    return Shader::Backend::SPIRV::EmitSPIRV(profile, shader.program);
}

template <typename Use>
std::vector<u32> EmitDoWhileLoop(HandleProgram& shader, bool invocation_index, Use&& use) {
    return EmitDoWhileLoop(shader, invocation_index, std::forward<Use>(use), [] {});
}

// Whether a SPIR-V module holds an instruction of an opcode.
bool HasSpirvOpcode(const std::vector<u32>& code, u32 opcode) {
    for (size_t word = 5; word < code.size(); word += code[word] >> 16) {
        REQUIRE((code[word] >> 16) != 0);
        if ((code[word] & 0xffff) == opcode) {
            return true;
        }
    }
    return false;
}
} // namespace

TEST_CASE("A constant buffer index a loop reads after the texture takes the first element",
          "[video_core][texture_handles]") {
    HandleProgram shader;
    auto& sample{SampleLoopCarriedHandle(shader, 160)};
    shader.Run();

    const auto& descriptor{shader.Descriptor(sample)};
    CHECK(descriptor.count == 1);
    CHECK(descriptor.cbuf_index == 2);
    CHECK(descriptor.cbuf_offset == 160);
    CHECK(sample.Arg(0).IsEmpty());
}

TEST_CASE("An index defined after the texture in its own block takes the first element",
          "[video_core][texture_handles]") {
    // block -> left -> left, left -> merge: the loop is one block, which reads the next handle
    // after it samples.
    HandleProgram shader;
    shader.block.AddBranch(&shader.left);
    shader.left.AddBranch(&shader.left);
    shader.left.AddBranch(&shader.merge);
    shader.program.blocks = {&shader.block, &shader.left, &shader.merge};
    shader.program.post_order_blocks = {&shader.merge, &shader.left, &shader.block};
    shader.env.cbuf_values = {{{2, 160}, 0xabc}};
    const Value undefined{shader.Emit(Opcode::UndefU32)};
    shader.insertion_block = &shader.left;
    const Value handle{shader.Emit(Opcode::Phi)};
    handle.Inst()->SetFlags(IR::Type::U32);
    auto& sample{shader.Sample(handle)};
    const Value index{shader.Emit(Opcode::GetRegister, {Value{IR::Reg::R0}})};
    const Value next{shader.Emit(Opcode::GetCbufU32, {Value{2U}, shader.Add(index, Value{160U})})};
    handle.Inst()->AddPhiOperand(&shader.block, undefined);
    handle.Inst()->AddPhiOperand(&shader.left, next);
    shader.Run();

    const auto& descriptor{shader.Descriptor(sample)};
    CHECK(descriptor.count == 1);
    CHECK(descriptor.cbuf_offset == 160);
    CHECK(sample.Arg(0).IsEmpty());
}

TEST_CASE("An image write whose index a loop reads after it writes no image",
          "[video_core][texture_handles]") {
    // The first element would be an image the shader never named.
    for (const auto type : {Shader::TextureType::Color2D, Shader::TextureType::Buffer}) {
        CAPTURE(type);
        HandleProgram shader;
        const IR::Inst& write{
            UseLoopCarriedHandle(shader, 160, false, [&](Value handle) -> IR::Inst& {
                return AccessImage(shader, Opcode::BindlessImageWrite, handle, type);
            })};
        shader.Run();

        CHECK(shader.program.info.image_descriptors.empty());
        CHECK(shader.program.info.image_buffer_descriptors.empty());
        CHECK(write.GetOpcode() == Opcode::Void);
    }
}

TEST_CASE("An image atomic whose index a loop reads after it changes no image and returns zero",
          "[video_core][texture_handles]") {
    for (const Opcode opcode : IMAGE_ATOMICS) {
        CAPTURE(opcode);
        HandleProgram shader;
        const IR::Inst* user{};
        UseLoopCarriedHandle(shader, 160, false, [&](Value handle) -> IR::Inst& {
            IR::Inst& atomic{AccessImage(shader, opcode, handle)};
            user = shader.Add(Value{&atomic}, Value{&atomic}).Inst();
            return atomic;
        });
        shader.Run();

        CHECK(shader.program.info.image_descriptors.empty());
        CHECK(user->Arg(0).Resolve() == Value{0U});
        CHECK(user->Arg(1).Resolve() == Value{0U});
    }
}

TEST_CASE("An image read whose index a loop reads after it takes the first element, unwritten",
          "[video_core][texture_handles]") {
    HandleProgram shader;
    const IR::Inst& read{UseLoopCarriedHandle(shader, 160, false, [&](Value handle) -> IR::Inst& {
        return AccessImage(shader, Opcode::BindlessImageRead, handle);
    })};
    shader.Run();

    CHECK(read.GetOpcode() == Opcode::ImageRead);
    CHECK(read.Arg(0).IsEmpty());
    REQUIRE(shader.program.info.image_descriptors.size() == 1);
    const auto& descriptor{shader.program.info.image_descriptors.front()};
    CHECK(descriptor.count == 1);
    CHECK(descriptor.cbuf_index == 2);
    CHECK(descriptor.cbuf_offset == 160);
    CHECK_FALSE(descriptor.is_written);
}

TEST_CASE("An image write or atomic whose index comes before it keeps its image array",
          "[video_core][texture_handles]") {
    for (const Opcode opcode : {Opcode::BindlessImageWrite, Opcode::BindlessImageAtomicIAdd32}) {
        CAPTURE(opcode);
        HandleProgram shader;
        MakeLoop(shader);
        shader.env.cbuf_values = {{{2, 160}, 0xabc}};
        const Value index{shader.Emit(Opcode::GetRegister, {Value{IR::Reg::R0}})};
        const Value handle{
            shader.Emit(Opcode::GetCbufU32, {Value{2U}, shader.Add(index, Value{160U})})};
        shader.insertion_block = &shader.left;
        const IR::Inst& access{AccessImage(shader, opcode, handle)};
        shader.Run();

        REQUIRE(shader.program.info.image_descriptors.size() == 1);
        const auto& descriptor{shader.program.info.image_descriptors.front()};
        CHECK(descriptor.is_written);
        CHECK(descriptor.count > 1);
        CHECK(descriptor.cbuf_offset == 160);
        REQUIRE_FALSE(access.Arg(0).IsEmpty());
        CHECK(access.Arg(0).InstRecursive()->GetOpcode() == Opcode::UMin32);
    }
}

TEST_CASE("An image write refused for its index does not take a word behind a load",
          "[video_core][texture_handles]") {
    // On entry the handle is loaded through a pointer in the constant buffer, which the search
    // through loads reaches before the word the latch reads at a late index.
    HandleProgram shader;
    MakeLoop(shader);
    shader.env.cbuf_values = {{{2, 16}, 0xabc}, {{2, 160}, 0xabc}};
    const Value pointer{shader.Emit(Opcode::GetCbufU32, {Value{2U}, Value{16U}})};
    const Value invocation{shader.Emit(Opcode::GetRegister, {Value{IR::Reg::R1}})};
    const Value entry{
        shader.Emit(Opcode::LoadStorage32, {Value{0U}, shader.Add(invocation, pointer)})};
    shader.insertion_block = &shader.left;
    const Value handle{shader.Emit(Opcode::Phi)};
    handle.Inst()->SetFlags(IR::Type::U32);
    const IR::Inst& write{AccessImage(shader, Opcode::BindlessImageWrite, handle)};
    shader.insertion_block = &shader.right;
    const Value index{shader.Emit(Opcode::GetRegister, {Value{IR::Reg::R0}})};
    Value next{shader.Emit(Opcode::GetCbufU32, {Value{2U}, shader.Add(index, Value{160U})})};
    for (int depth = 0; depth < 4; ++depth) {
        next = shader.Emit(Opcode::BitwiseXor32, {next, Value{0U}});
    }
    handle.Inst()->AddPhiOperand(&shader.block, entry);
    handle.Inst()->AddPhiOperand(&shader.right, next);
    shader.Run();

    CHECK(shader.program.info.image_descriptors.empty());
    CHECK(write.GetOpcode() == Opcode::Void);
}

TEST_CASE("An image write takes no first element of an array behind a load read after it",
          "[video_core][texture_handles]") {
    // The latch loads the next handle through a pointer it reads at an index: only the search
    // through loads finds that word. A read keeps its first element, and so does a write where the
    // pass gives the table one element, which uses no index.
    const Opcode opcode{GENERATE(Opcode::BindlessImageWrite, Opcode::BindlessImageRead)};
    const u32 base{GENERATE(160U, 0x3FF8U)};
    CAPTURE(opcode, base);
    HandleProgram shader;
    MakeLoop(shader);
    shader.env.cbuf_values = {{{2, base}, 0xabc}};
    const Value undefined{shader.Emit(Opcode::UndefU32)};
    shader.insertion_block = &shader.left;
    const Value handle{shader.Emit(Opcode::Phi)};
    handle.Inst()->SetFlags(IR::Type::U32);
    const IR::Inst& access{AccessImage(shader, opcode, handle)};
    shader.insertion_block = &shader.right;
    const Value index{shader.Emit(Opcode::GetRegister, {Value{IR::Reg::R0}})};
    const Value pointer{
        shader.Emit(Opcode::GetCbufU32, {Value{2U}, shader.Add(index, Value{base})})};
    const Value next{shader.Emit(Opcode::LoadStorage32, {Value{0U}, pointer})};
    handle.Inst()->AddPhiOperand(&shader.block, undefined);
    handle.Inst()->AddPhiOperand(&shader.right, next);
    shader.Run();

    const bool is_write{opcode == Opcode::BindlessImageWrite};
    if (is_write && base == 160) {
        CHECK(shader.program.info.image_descriptors.empty());
        CHECK(access.GetOpcode() == Opcode::Void);
    } else {
        REQUIRE(shader.program.info.image_descriptors.size() == 1);
        CHECK(shader.program.info.image_descriptors.front().cbuf_offset == base);
        CHECK(shader.program.info.image_descriptors.front().is_written == is_write);
    }
}

TEST_CASE("An image write or atomic whose index comes after it takes no handle program",
          "[video_core][texture_handles]") {
    // The latch's index is a storage buffer word, so a handle program can be built, but it gives
    // one handle for every iteration: the entry's where the loop has two, and where it has one,
    // the latch's as of the start of the draw, though the loop may write that word.
    const Opcode opcode{GENERATE(Opcode::BindlessImageWrite, Opcode::BindlessImageAtomicIAdd32)};
    const bool entry_handle{GENERATE(false, true)};
    CAPTURE(opcode, entry_handle);
    HandleProgram shader;
    MakeLoop(shader);
    shader.env.cbuf_values = {{{2, 16}, 0xabc}, {{2, 160}, 0xabc}};
    const Value entry{entry_handle ? shader.Emit(Opcode::GetCbufU32, {Value{2U}, Value{16U}})
                                   : shader.Emit(Opcode::UndefU32)};
    shader.insertion_block = &shader.left;
    const Value handle{shader.Emit(Opcode::Phi)};
    handle.Inst()->SetFlags(IR::Type::U32);
    const IR::Inst& access{AccessImage(shader, opcode, handle)};
    shader.insertion_block = &shader.right;
    const Value next{
        shader.Emit(Opcode::GetCbufU32, {Value{2U}, shader.Add(shader.Storage(0), Value{160U})})};
    handle.Inst()->AddPhiOperand(&shader.block, entry);
    handle.Inst()->AddPhiOperand(&shader.right, next);
    shader.Run();

    CHECK(shader.program.info.image_descriptors.empty());
    CHECK(shader.program.info.handle_programs.empty());
    CHECK(access.GetOpcode() ==
          (opcode == Opcode::BindlessImageWrite ? Opcode::Void : Opcode::Identity));
}

TEST_CASE("A table with room for one element keeps it where its index comes later",
          "[video_core][texture_handles]") {
    // The count is a cap (16 bytes per descriptor the host allows), not the table's size, and an
    // address of one element uses no index, so nothing is missing where the image is accessed.
    const Opcode opcode{GENERATE(Opcode::BindlessImageWrite, Opcode::BindlessImageAtomicIAdd32,
                                 Opcode::BindlessImageRead)};
    const bool low_limit{GENERATE(false, true)};
    CAPTURE(opcode, low_limit);
    const u32 base{low_limit ? 160U : 0x3FF8U};
    HandleProgram shader;
    if (low_limit) {
        shader.sampled_image_limit = 1;
    }
    UseLoopCarriedHandle(shader, base, false, [&](Value handle) -> IR::Inst& {
        return AccessImage(shader, opcode, handle);
    });
    shader.Run();

    REQUIRE(shader.program.info.image_descriptors.size() == 1);
    const auto& descriptor{shader.program.info.image_descriptors.front()};
    CHECK(descriptor.count == 1);
    CHECK(descriptor.cbuf_offset == base);
    CHECK(descriptor.is_written == (opcode != Opcode::BindlessImageRead));
}

TEST_CASE("A dropped image atomic can be the index of another texture",
          "[video_core][texture_handles]") {
    // The atomic's result selects the texture of a table: in the atomic's block, visited after
    // it, or in the latch, which the pass visits before it.
    const bool in_latch{GENERATE(false, true)};
    const bool scaled{GENERATE(false, true)};
    CAPTURE(in_latch, scaled);
    HandleProgram shader;
    const IR::Inst* sample{};
    const auto sample_table{[&](Value atomic) {
        const Value index{scaled ? shader.Emit(Opcode::ShiftLeftLogical32, {atomic, Value{3U}})
                                 : atomic};
        sample = &shader.Sample(
            shader.Emit(Opcode::GetCbufU32, {Value{2U}, shader.Add(index, Value{0x100U})}));
    }};
    Value atomic;
    const std::vector<u32> code{EmitDoWhileLoop(
        shader, true,
        [&](Value handle) {
            atomic = Value{&AccessImage(shader, Opcode::BindlessImageAtomicIAdd32, handle)};
            if (!in_latch) {
                sample_table(atomic);
            }
        },
        [&] {
            if (in_latch) {
                sample_table(atomic);
            }
        })};

    CHECK(shader.program.info.image_descriptors.empty());
    CHECK(atomic.Resolve() == Value{0U});
    const auto& descriptor{shader.Descriptor(*sample)};
    CHECK(descriptor.cbuf_index == 2);
    CHECK(descriptor.cbuf_offset == 0x100);
    CHECK(descriptor.count > 1);
    CHECK(code.size() > 5);
}

namespace {
// A handle in the table of c2 at 0x100, at the element index selects
Value TableHandle(HandleProgram& shader, Value index) {
    shader.env.cbuf_values.insert({{2, 0x100}, 0xabc});
    const Value offset{shader.Emit(Opcode::ShiftLeftLogical32, {index, Value{3U}})};
    return shader.Emit(Opcode::GetCbufU32, {Value{2U}, shader.Add(offset, Value{0x100U})});
}
} // namespace

TEST_CASE("An image write or atomic indexed by a dropped atomic is dropped",
          "[video_core][texture_handles]") {
    // The first atomic is dropped for its index. The second access selects its image with the
    // atomic's result, straight or through other instructions; with zero for it, it would write
    // the table's first image.
    enum class Through { Nothing, StorageLoad, CompositeExtract, Phi };
    const Opcode opcode{GENERATE(Opcode::BindlessImageWrite, Opcode::BindlessImageAtomicIAdd32)};
    const Through through{
        GENERATE(Through::Nothing, Through::StorageLoad, Through::CompositeExtract, Through::Phi)};
    CAPTURE(opcode, static_cast<int>(through));
    HandleProgram shader;
    const IR::Inst* second{};
    UseLoopCarriedHandle(shader, 160, false, [&](Value handle) -> IR::Inst& {
        IR::Inst* const phi{shader.Emit(Opcode::Phi).Inst()};
        phi->SetFlags(IR::Type::U32);
        IR::Inst& atomic{AccessImage(shader, Opcode::BindlessImageAtomicIAdd32, handle)};
        Value index{&atomic};
        switch (through) {
        case Through::Nothing:
            break;
        case Through::StorageLoad:
            index = shader.Emit(Opcode::LoadStorage32, {Value{0U}, index});
            break;
        case Through::CompositeExtract:
            index = shader.Emit(
                Opcode::CompositeExtractU32x2,
                {shader.Emit(Opcode::CompositeConstructU32x2, {Value{7U}, index}), Value{1U}});
            break;
        case Through::Phi:
            // The previous iteration's result, in a cycle with itself.
            phi->AddPhiOperand(&shader.block, Value{0U});
            phi->AddPhiOperand(&shader.right, Value{phi});
            phi->AddPhiOperand(&shader.right, index);
            index = Value{phi};
            break;
        }
        second = &AccessImage(shader, opcode, TableHandle(shader, index));
        return atomic;
    });
    shader.Run();

    CHECK(shader.program.info.image_descriptors.empty());
    CHECK(second->GetOpcode() ==
          (opcode == Opcode::BindlessImageWrite ? Opcode::Void : Opcode::Identity));
}

TEST_CASE("Image accesses indexed by dropped atomics are dropped one after another",
          "[video_core][texture_handles]") {
    // Two atomics and a write, each selecting its image with the atomic before it, after the first
    // one, whose index comes later. The pass visits the latch before the header, so a link in the
    // latch is seen before the one in the header that drops it.
    const u32 links_in_header{GENERATE(0U, 1U, 2U, 3U)};
    CAPTURE(links_in_header);
    HandleProgram shader;
    const IR::Inst* write{};
    Value index;
    const auto emit_links{[&](u32 begin, u32 end) {
        for (u32 link = begin; link < end; ++link) {
            const Value handle{TableHandle(shader, index)};
            if (link < 2) {
                index = Value{&AccessImage(shader, Opcode::BindlessImageAtomicIAdd32, handle)};
            } else {
                write = &AccessImage(shader, Opcode::BindlessImageWrite, handle);
            }
        }
    }};
    const std::vector<u32> code{EmitDoWhileLoop(
        shader, true,
        [&](Value handle) {
            index = Value{&AccessImage(shader, Opcode::BindlessImageAtomicIAdd32, handle)};
            emit_links(0, links_in_header);
        },
        [&] { emit_links(links_in_header, 3); })};

    CHECK(shader.program.info.image_descriptors.empty());
    CHECK(write->GetOpcode() == Opcode::Void);
    CHECK(code.size() > 5);
}

TEST_CASE("An image access whose index does not come from a dropped atomic stays",
          "[video_core][texture_handles]") {
    // An array indexed by a register keeps its element, also where an atomic stores the dropped
    // atomic's result; an array indexed by that result stays if it is only read.
    const bool read_by_dropped{GENERATE(false, true)};
    const Opcode opcode{
        read_by_dropped ? Opcode::BindlessImageRead
                        : GENERATE(Opcode::BindlessImageWrite, Opcode::BindlessImageAtomicIAdd32)};
    CAPTURE(read_by_dropped, opcode);
    HandleProgram shader;
    const IR::Inst* access{};
    Value index;
    UseLoopCarriedHandle(shader, 160, false, [&](Value handle) -> IR::Inst& {
        index = shader.Emit(Opcode::GetRegister, {Value{IR::Reg::R5}});
        IR::Inst& atomic{AccessImage(shader, Opcode::BindlessImageAtomicIAdd32, handle)};
        IR::Inst& kept{AccessImage(shader, opcode,
                                   TableHandle(shader, read_by_dropped ? Value{&atomic} : index))};
        if (opcode == Opcode::BindlessImageAtomicIAdd32) {
            kept.SetArg(2, Value{&atomic});
        }
        access = &kept;
        return atomic;
    });
    shader.Run();

    REQUIRE(shader.program.info.image_descriptors.size() == 1);
    const auto& descriptor{shader.program.info.image_descriptors.front()};
    CHECK(descriptor.cbuf_offset == 0x100);
    CHECK(descriptor.count > 1);
    CHECK(descriptor.is_written == !read_by_dropped);
    REQUIRE_FALSE(access->Arg(0).IsEmpty());
    if (!read_by_dropped) {
        const IR::Inst* const element{access->Arg(0).InstRecursive()->Arg(0).InstRecursive()};
        REQUIRE(element->GetOpcode() == Opcode::ShiftRightLogical32);
        CHECK(element->Arg(0).InstRecursive()->Arg(0).Resolve() == index.Resolve());
    }
}

TEST_CASE("A one-element image write whose index is a dropped atomic stays",
          "[video_core][texture_handles]") {
    // It uses no index, so the atomic's result doesn't change what it writes.
    HandleProgram shader;
    const IR::Inst* second{};
    UseLoopCarriedHandle(shader, 160, false, [&](Value handle) -> IR::Inst& {
        IR::Inst& atomic{AccessImage(shader, Opcode::BindlessImageAtomicIAdd32, handle)};
        shader.env.cbuf_values.insert({{2, 0x3FF8}, 0xabc});
        const Value offset{shader.Emit(Opcode::ShiftLeftLogical32, {Value{&atomic}, Value{3U}})};
        second = &AccessImage(
            shader, Opcode::BindlessImageWrite,
            shader.Emit(Opcode::GetCbufU32, {Value{2U}, shader.Add(offset, Value{0x3FF8U})}));
        return atomic;
    });
    shader.Run();

    REQUIRE(shader.program.info.image_descriptors.size() == 1);
    CHECK(shader.program.info.image_descriptors.front().cbuf_offset == 0x3FF8);
    CHECK(shader.program.info.image_descriptors.front().count == 1);
    CHECK(second->GetOpcode() == Opcode::ImageWrite);
}

TEST_CASE("An image access indexed by an atomic of a one-element table keeps its index",
          "[video_core][texture_handles]") {
    HandleProgram shader;
    const IR::Inst* second{};
    IR::Inst& atomic{UseLoopCarriedHandle(shader, 0x3FF8, false, [&](Value handle) -> IR::Inst& {
        IR::Inst& first{AccessImage(shader, Opcode::BindlessImageAtomicIAdd32, handle)};
        second =
            &AccessImage(shader, Opcode::BindlessImageWrite, TableHandle(shader, Value{&first}));
        return first;
    })};
    shader.Run();

    CHECK(shader.program.info.image_descriptors.size() == 2);
    CHECK(atomic.GetOpcode() == Opcode::ImageAtomicIAdd32);
    REQUIRE_FALSE(second->Arg(0).IsEmpty());
    const IR::Inst* const element{second->Arg(0).InstRecursive()->Arg(0).InstRecursive()};
    REQUIRE(element->GetOpcode() == Opcode::ShiftRightLogical32);
    CHECK(element->Arg(0).InstRecursive()->Arg(0).Resolve() == Value{&atomic});
}

TEST_CASE("A constant buffer handle at an offset left unfolded selects its element",
          "[video_core][texture_handles]") {
    HandleProgram shader;
    shader.env.cbuf_values = {{{2, 160}, 0xabc}};
    auto& sample{shader.Sample(
        shader.Emit(Opcode::GetCbufU32, {Value{2U}, shader.Add(Value{160U}, Value{8U})}))};
    shader.Run();

    const auto& descriptor{shader.Descriptor(sample)};
    CHECK(descriptor.cbuf_offset == 160);
    CHECK(descriptor.count > 1);
    REQUIRE_FALSE(sample.Arg(0).IsEmpty());
    const IR::Inst* const selection{sample.Arg(0).InstRecursive()};
    REQUIRE(selection->GetOpcode() == Opcode::UMin32);
    const IR::Inst* const element{selection->Arg(0).InstRecursive()};
    REQUIRE(element->GetOpcode() == Opcode::ShiftRightLogical32);
    CHECK(element->Arg(0).U32() == 8);
    CHECK(element->Arg(1).U32() == 3);
}

TEST_CASE("An image write or atomic of a handle read from a storage buffer keeps its program",
          "[video_core][texture_handles]") {
    const Opcode opcode{GENERATE(Opcode::BindlessImageWrite, Opcode::BindlessImageAtomicIAdd32)};
    CAPTURE(opcode);
    HandleProgram shader;
    AccessImage(shader, opcode, shader.Storage(4));
    shader.Run();

    REQUIRE(shader.program.info.image_descriptors.size() == 1);
    CHECK(shader.program.info.image_descriptors.front().is_written);
    CHECK(shader.program.info.image_descriptors.front().handle_program == 0);
}

TEST_CASE("A constant buffer index defined before a loop indexes a texture array in it",
          "[video_core][texture_handles]") {
    // The same read in one block gives the array the loop's read must keep.
    HandleProgram flat;
    flat.env.cbuf_values = {{{2, 160}, 0xabc}};
    const Value flat_index{flat.Emit(Opcode::GetRegister, {Value{IR::Reg::R0}})};
    auto& flat_sample{
        flat.Sample(flat.Emit(Opcode::GetCbufU32, {Value{2U}, flat.Add(flat_index, Value{160U})}))};
    flat.Run();
    const u32 count{flat.Descriptor(flat_sample).count};
    REQUIRE(count > 1);

    HandleProgram shader;
    MakeLoop(shader);
    shader.env.cbuf_values = {{{2, 160}, 0xabc}};
    const Value index{shader.Emit(Opcode::GetRegister, {Value{IR::Reg::R0}})};
    const Value handle{
        shader.Emit(Opcode::GetCbufU32, {Value{2U}, shader.Add(index, Value{160U})})};
    shader.insertion_block = &shader.left;
    auto& sample{shader.Sample(handle)};
    shader.Run();

    const auto& descriptor{shader.Descriptor(sample)};
    CHECK(descriptor.count == count);
    CHECK(descriptor.cbuf_index == 2);
    CHECK(descriptor.cbuf_offset == 160);
    REQUIRE_FALSE(sample.Arg(0).IsEmpty());
    CHECK(sample.Arg(0).InstRecursive()->GetOpcode() == Opcode::UMin32);
}

TEST_CASE("An index read under the texture's condition in an earlier block indexes its array",
          "[video_core][texture_handles]") {
    // if (c) { handle = cbuf[index + 160]; } if (c) { sample(handle); }: the read's block doesn't
    // dominate the sample's, but the index is emitted before it and defined wherever it runs.
    HandleProgram shader;
    IR::Block& first{shader.block};
    IR::Block& first_body{shader.left};
    IR::Block& second{shader.right};
    IR::Block& second_body{shader.merge};
    IR::Block exit{shader.pool};
    first.AddBranch(&first_body);
    first.AddBranch(&second);
    first_body.AddBranch(&second);
    second.AddBranch(&second_body);
    second.AddBranch(&exit);
    second_body.AddBranch(&exit);
    shader.program.blocks = {&first, &first_body, &second, &second_body, &exit};
    shader.program.post_order_blocks = {&exit, &second_body, &second, &first_body, &first};
    shader.env.cbuf_values = {{{2, 160}, 0xabc}};

    const Value condition{shader.Emit(
        Opcode::IEqual, {shader.Emit(Opcode::GetRegister, {Value{IR::Reg::R1}}), Value{0U}})};
    const Value undefined{shader.Emit(Opcode::UndefU32)};
    shader.Emit(Opcode::ConditionRef, {condition});
    shader.insertion_block = &first_body;
    const Value index{shader.Emit(Opcode::GetRegister, {Value{IR::Reg::R0}})};
    const Value read{shader.Emit(Opcode::GetCbufU32, {Value{2U}, shader.Add(index, Value{160U})})};
    shader.insertion_block = &second;
    const Value handle{shader.Emit(Opcode::Phi)};
    handle.Inst()->SetFlags(IR::Type::U32);
    handle.Inst()->AddPhiOperand(&first, undefined);
    handle.Inst()->AddPhiOperand(&first_body, read);
    shader.Emit(Opcode::ConditionRef, {condition});
    shader.insertion_block = &second_body;
    auto& sample{shader.Sample(handle)};
    shader.Run();

    const auto& descriptor{shader.Descriptor(sample)};
    CHECK(descriptor.count > 1);
    CHECK(descriptor.cbuf_index == 2);
    CHECK(descriptor.cbuf_offset == 160);
    REQUIRE_FALSE(sample.Arg(0).IsEmpty());
    CHECK(sample.Arg(0).InstRecursive()->GetOpcode() == Opcode::UMin32);
}

TEST_CASE("An index that is a Phi of an earlier block indexes its texture array",
          "[video_core][texture_handles]") {
    // The loop's header keeps the index in a Phi and reads the handle at it; the latch samples,
    // then steps the index.
    HandleProgram shader;
    MakeLoop(shader);
    shader.env.cbuf_values = {{{2, 160}, 0xabc}};
    const Value first_index{shader.Emit(Opcode::GetRegister, {Value{IR::Reg::R0}})};
    shader.insertion_block = &shader.left;
    const Value index{shader.Emit(Opcode::Phi)};
    index.Inst()->SetFlags(IR::Type::U32);
    const Value handle{
        shader.Emit(Opcode::GetCbufU32, {Value{2U}, shader.Add(index, Value{160U})})};
    shader.insertion_block = &shader.right;
    auto& sample{shader.Sample(handle)};
    const Value next_index{shader.Add(index, Value{8U})};
    index.Inst()->AddPhiOperand(&shader.block, first_index);
    index.Inst()->AddPhiOperand(&shader.right, next_index);
    shader.Run();

    const auto& descriptor{shader.Descriptor(sample)};
    CHECK(descriptor.count > 1);
    CHECK(descriptor.cbuf_index == 2);
    CHECK(descriptor.cbuf_offset == 160);
    REQUIRE_FALSE(sample.Arg(0).IsEmpty());
    CHECK(sample.Arg(0).InstRecursive()->GetOpcode() == Opcode::UMin32);
}

TEST_CASE("A loop-carried handle whose index comes after the texture emits SPIR-V",
          "[video_core][texture_handles]") {
    // The backend had no value for that index at the sample, and Sirit aborted.
    HandleProgram shader;
    const IR::Inst* sample{};
    const std::vector<u32> code{
        EmitDoWhileLoop(shader, false, [&](Value handle) { sample = &shader.Sample(handle); })};
    CHECK(sample->Arg(0).IsEmpty());
    CHECK(code.size() > 5);
}

TEST_CASE("An image write or atomic refused for its index emits SPIR-V without the access",
          "[video_core][texture_handles]") {
    constexpr u32 OP_IMAGE_TEXEL_POINTER{60};
    constexpr u32 OP_IMAGE_WRITE{99};
    const Opcode opcode{GENERATE(Opcode::BindlessImageWrite, Opcode::BindlessImageAtomicIAdd32)};
    const bool invocation_index{GENERATE(false, true)};
    CAPTURE(opcode, invocation_index);
    HandleProgram shader;
    const std::vector<u32> code{EmitDoWhileLoop(shader, invocation_index, [&](Value handle) {
        const Value access{&AccessImage(shader, opcode, handle)};
        if (opcode != Opcode::BindlessImageWrite) {
            shader.Emit(Opcode::SetFragColor,
                        {Value{0U}, Value{0U}, shader.Emit(Opcode::BitCastF32U32, {access})});
        }
    })};
    CHECK(code.size() > 5);
    CHECK_FALSE(HasSpirvOpcode(code, OP_IMAGE_WRITE));
    CHECK_FALSE(HasSpirvOpcode(code, OP_IMAGE_TEXEL_POINTER));
}

TEST_CASE("An image write or atomic of a one-element table with a later index emits SPIR-V",
          "[video_core][texture_handles]") {
    constexpr u32 OP_IMAGE_TEXEL_POINTER{60};
    constexpr u32 OP_IMAGE_WRITE{99};
    const bool is_write{GENERATE(false, true)};
    HandleProgram shader;
    shader.sampled_image_limit = 1;
    const std::vector<u32> code{EmitDoWhileLoop(shader, true, [&](Value handle) {
        AccessImage(shader,
                    is_write ? Opcode::BindlessImageWrite : Opcode::BindlessImageAtomicIAdd32,
                    handle);
    })};
    CHECK(HasSpirvOpcode(code, is_write ? OP_IMAGE_WRITE : OP_IMAGE_TEXEL_POINTER));
}

TEST_CASE("A loop's handle refused for its index becomes a handle table array",
          "[video_core][texture_handles]") {
    // The latch reads the next handle at the light index, read for each invocation before the
    // loop, scaled to a descriptor: the scaled index comes after the sample, the light index not.
    HandleProgram shader;
    MakeLoop(shader);
    shader.env.cbuf_values = {{{2, 0}, 0xabc}};
    const Value list_offset{shader.Emit(Opcode::GetRegister, {Value{IR::Reg::R0}})};
    const Value light{shader.Emit(Opcode::LoadStorage32, {Value{0U}, list_offset})};
    const Value undefined{shader.Emit(Opcode::UndefU32)};
    shader.insertion_block = &shader.left;
    const Value handle{shader.Emit(Opcode::Phi)};
    handle.Inst()->SetFlags(IR::Type::U32);
    auto& sample{shader.Sample(handle)};
    shader.insertion_block = &shader.right;
    const Value scaled{shader.Emit(Opcode::ShiftLeftLogical32, {light, Value{3U}})};
    const Value next{shader.Emit(Opcode::GetCbufU32, {Value{2U}, scaled})};
    handle.Inst()->AddPhiOperand(&shader.block, undefined);
    handle.Inst()->AddPhiOperand(&shader.right, next);
    shader.Run();

    const auto& descriptor{shader.Descriptor(sample)};
    CHECK(descriptor.count > 1);
    REQUIRE(descriptor.handle_program < shader.program.info.handle_programs.size());
    // Element k is the handle at k descriptors into the constant buffer.
    for (const u32 element : {0U, 1U, 5U}) {
        const auto result{Shader::EvaluateHandleProgram(
            shader.program.info.handle_programs[descriptor.handle_program],
            [](u32 index, u32 offset) -> u32 {
                REQUIRE(index == 2);
                return 0x1000 + offset;
            },
            [](u32, u32) -> u32 { throw std::logic_error("Unexpected evaluator storage read"); },
            element)};
        REQUIRE(result.has_value());
        CHECK(*result == 0x1000 + element * 8);
    }
    REQUIRE_FALSE(sample.Arg(0).IsEmpty());
    const IR::Inst* const selection{sample.Arg(0).InstRecursive()};
    REQUIRE(selection->GetOpcode() == Opcode::UMin32);
    CHECK(selection->Arg(0).Resolve() == light.Resolve());
}

TEST_CASE("A loop's constant buffer read with room for one texture keeps its static descriptor",
          "[video_core][texture_handles]") {
    // Past the bytes a texture array can index from (16 per descriptor the host allows), the read
    // is a single texture at its base: the index that isn't defined at the sample is never used. A
    // storage buffer index would let a handle program be built for the read if it were refused.
    HandleProgram shader;
    auto& sample{SampleLoopCarriedHandle(shader, 0x8000, true)};
    shader.Run();

    const auto& descriptor{shader.Descriptor(sample)};
    CHECK(descriptor.count == 1);
    CHECK(descriptor.handle_program == ~0U);
    CHECK(descriptor.cbuf_index == 2);
    CHECK(descriptor.cbuf_offset == 0x8000);
    CHECK(sample.Arg(0).IsEmpty());
}

TEST_CASE("Hosts without handle table arrays keep the word the earlier search finds",
          "[video_core][texture_handles]") {
    for (const bool supported : {false, true}) {
        CAPTURE(supported);
        HandleProgram shader;
        shader.handle_table_arrays = supported;
        shader.env.cbuf_values = {{{0, 0x520}, 0xabc}};
        // The table's address is a constant buffer word, the one the earlier search binds.
        const Value list_offset{shader.Emit(Opcode::GetRegister, {Value{IR::Reg::R0}})};
        const Value light{shader.Emit(Opcode::LoadStorage32, {Value{0U}, list_offset})};
        const Value entry{shader.Emit(Opcode::IMul32, {light, Value{96U}})};
        const Value table{shader.Emit(Opcode::GetCbufU32, {Value{0U}, Value{0x520U}})};
        const Value handle{
            shader.Emit(Opcode::LoadStorage32, {Value{1U}, shader.Add(entry, table)})};
        auto& sample{shader.Sample(handle)};
        shader.Run();

        const auto& descriptor{shader.Descriptor(sample)};
        CHECK(descriptor.count == (supported ? 64U : 1U));
        CHECK((descriptor.handle_program != ~0U) == supported);
        CHECK(descriptor.cbuf_offset == (supported ? 0U : 0x520U));
    }
}

TEST_CASE("Handle tracking skips the floating-point math a reused register leads to",
          "[video_core][texture_handles]") {
    // The handle register holds a storage word on one path and a float result on the other: no
    // constant buffer word behind the float math is the handle.
    HandleProgram shader;
    shader.insertion_block = &shader.left;
    const Value handle{shader.Storage(0)};
    shader.insertion_block = &shader.right;
    const Value word{shader.Emit(Opcode::GetCbufU32, {Value{3U}, Value{0x10U}})};
    const Value sum{
        shader.Emit(Opcode::FPAdd32, {shader.Emit(Opcode::BitCastF32U32, {word}), Value{1.0f}})};
    const Value reused{shader.Emit(Opcode::BitCastU32F32, {sum})};
    auto& sample{shader.Sample(shader.Phi(handle, reused))};
    shader.Run();

    CHECK(shader.Descriptor(sample).handle_program != ~0U);
    CHECK(shader.Evaluate(sample) == 0x1234);
}

TEST_CASE("Dual vertex programs join the descriptors and storage buffers of both halves",
          "[video_core][texture_handles]") {
    // Vertex A samples a 2D and a 3D texture with the handle at offset 4 of its storage buffer 0,
    // and stores that word. Vertex B samples a texture with the handle at offset 0 of its buffer
    // 0, and Vertex A's 2D texture and an array texture with the handle Vertex A reads, at offset
    // 4 of its buffer 1, which is Vertex A's buffer 0; it stores that word in its buffer 0. Vertex
    // B's buffers swap bindings when they join, and its textures go past Vertex A's or onto them.
    using Shader::TextureType;
    HandleProgram vertex_a;
    HandleProgram vertex_b;
    vertex_a.program.stage = Shader::Stage::VertexA;
    vertex_b.program.stage = Shader::Stage::VertexB;
    // Outputs a sample's result, which keeps the sample through dead code elimination.
    size_t outputs{};
    const auto keep = [&outputs](HandleProgram& shader, IR::Inst& sample) {
        IR::IREmitter ir{*shader.insertion_block};
        ir.SetAttribute(IR::Attribute::Generic0X + outputs++ * 4,
                        IR::F32{ir.CompositeExtract(Value{&sample}, 0)}, ir.Imm32(0));
    };
    const Value word_a{vertex_a.Storage(4)};
    auto& sample_a{vertex_a.Sample(word_a)};
    auto& volume_a{vertex_a.Sample(word_a, TextureType::Color3D)};
    keep(vertex_a, sample_a);
    keep(vertex_a, volume_a);
    auto& store_a{*vertex_a.Emit(Opcode::WriteStorage32, {Value{0U}, Value{8U}, word_a}).Inst()};
    auto& sample_b{vertex_b.Sample(vertex_b.Storage(0))};
    const Value word_b{vertex_b.Emit(Opcode::LoadStorage32, {Value{1U}, Value{4U}})};
    auto& shared_b{vertex_b.Sample(word_b)};
    auto& array_b{vertex_b.Sample(word_b, TextureType::ColorArray2D)};
    keep(vertex_b, sample_b);
    keep(vertex_b, shared_b);
    keep(vertex_b, array_b);
    auto& store_b{*vertex_b.Emit(Opcode::WriteStorage32, {Value{0U}, Value{8U}, word_b}).Inst()};
    vertex_a.Run();
    vertex_b.Run();
    vertex_a.program.info.storage_buffers_descriptors.push_back(
        {.cbuf_index = 0, .cbuf_offset = 0x10, .count = 1, .is_written = false});
    vertex_b.program.info.storage_buffers_descriptors.push_back(
        {.cbuf_index = 0, .cbuf_offset = 0x20, .count = 1, .is_written = false});
    vertex_b.program.info.storage_buffers_descriptors.push_back(
        {.cbuf_index = 0, .cbuf_offset = 0x10, .count = 1, .is_written = false});
    REQUIRE(vertex_a.program.info.handle_programs.size() == 1);
    REQUIRE(vertex_b.program.info.handle_programs.size() == 2);
    REQUIRE(vertex_a.program.info.texture_descriptors.size() == 2);
    REQUIRE(vertex_b.program.info.texture_descriptors.size() == 3);
    const auto program_a{vertex_a.program.info.handle_programs.front()};
    for (HandleProgram* const half : {&vertex_a, &vertex_b}) {
        half->program.syntax_list = {
            {{.block = &half->block}, IR::AbstractSyntaxNode::Type::Block},
            {{}, IR::AbstractSyntaxNode::Type::Return},
        };
    }
    const Shader::HostTranslateInfo host{};
    const IR::Program merged{Shader::Maxwell::MergeDualVertexPrograms(
        vertex_a.program, vertex_b.program, vertex_b.env, host)};

    const auto& info{merged.info};
    REQUIRE(info.storage_buffers_descriptors.size() == 2);
    CHECK(info.storage_buffers_descriptors[0].cbuf_offset == 0x10);
    CHECK(info.storage_buffers_descriptors[1].cbuf_offset == 0x20);
    // Vertex A's program keeps its index, and Vertex B's reading the same word is that one.
    REQUIRE(info.handle_programs.size() == 2);
    CHECK(info.handle_programs.front() == program_a);
    REQUIRE(info.texture_descriptors.size() == 4);
    // The storage buffer whose address constant buffer 0 holds at 0x10 is at 0x2000, the one at
    // 0x20 at 0x3000; a program reading the wrong one gets 0xd0 or 0xd4.
    constexpr GPUVAddr cbuf = 0x1000;
    HandleTestMemory memory;
    memory.words[cbuf + 0x10] = 0x2000;
    memory.words[cbuf + 0x20] = 0x3000;
    memory.words[0x2004] = 0xa0;
    memory.words[0x3000] = 0xb0;
    memory.words[0x2000] = 0xd0;
    memory.words[0x3004] = 0xd4;
    const auto cbuf_address = [](u32 index) -> GPUVAddr { return index == 0 ? cbuf : 0; };
    // Each instruction reads the texture and the storage buffer it read before the merge.
    const auto descriptor_index = [](const IR::Inst& sample) -> u32 {
        return sample.Flags<IR::TextureInstInfo>().descriptor_index;
    };
    const auto texture = [&](const IR::Inst& sample) {
        REQUIRE(descriptor_index(sample) < info.texture_descriptors.size());
        const auto& descriptor{info.texture_descriptors[descriptor_index(sample)]};
        REQUIRE(descriptor.handle_program < info.handle_programs.size());
        return std::pair{descriptor.type,
                         VideoCommon::EvaluateTextureHandle(info, descriptor.handle_program, memory,
                                                            cbuf_address, 0)};
    };
    CHECK(texture(sample_a) == std::pair{TextureType::Color2D, 0xa0U});
    CHECK(texture(volume_a) == std::pair{TextureType::Color3D, 0xa0U});
    CHECK(texture(sample_b) == std::pair{TextureType::Color2D, 0xb0U});
    CHECK(texture(shared_b) == std::pair{TextureType::Color2D, 0xa0U});
    CHECK(texture(array_b) == std::pair{TextureType::ColorArray2D, 0xa0U});
    CHECK(descriptor_index(shared_b) == descriptor_index(sample_a));
    const auto buffer = [&](const IR::Inst& inst) {
        REQUIRE(inst.Arg(0).IsImmediate());
        REQUIRE(inst.Arg(0).U32() < info.storage_buffers_descriptors.size());
        return info.storage_buffers_descriptors[inst.Arg(0).U32()].cbuf_offset;
    };
    CHECK(buffer(*word_a.Inst()) == 0x10);
    CHECK(buffer(store_a) == 0x10);
    CHECK(buffer(*word_b.Inst()) == 0x10);
    CHECK(buffer(store_b) == 0x20);
}

TEST_CASE("Joined descriptor indices follow the list each instruction reads",
          "[video_core][texture_handles]") {
    // Descriptor i of each kind moves to element i of its kind's list, storage buffer binding i
    // to element i of the bindings.
    HandleProgram shader;
    const Value none{};
    const auto texture = [&](Opcode opcode, std::initializer_list<Value> args,
                             Shader::TextureType type, u32 index) -> IR::Inst& {
        IR::Inst& inst{*shader.Emit(opcode, args).Inst()};
        IR::TextureInstInfo flags{};
        flags.type.Assign(type);
        flags.descriptor_index.Assign(index);
        inst.SetFlags(flags);
        return inst;
    };
    using Shader::TextureType;
    auto& texel_fetch{
        texture(Opcode::ImageFetch, {none, none, none, none, none}, TextureType::Buffer, 0)};
    auto& sample{
        texture(Opcode::ImageSampleImplicitLod, {none, none, none, none}, TextureType::Color2D, 1)};
    auto& texel_read{texture(Opcode::ImageRead, {none, none}, TextureType::Buffer, 0)};
    auto& image_write{texture(Opcode::ImageWrite, {none, none, none}, TextureType::Color2D, 1)};
    auto& image_atomic{
        texture(Opcode::ImageAtomicIAdd32, {none, none, none}, TextureType::Color2D, 0)};
    auto& texture_scaled{*shader.Emit(Opcode::IsTextureScaled, {Value{1U}}).Inst()};
    auto& image_scaled{*shader.Emit(Opcode::IsImageScaled, {Value{1U}}).Inst()};
    auto& load{*shader.Emit(Opcode::LoadStorage32, {Value{1U}, none}).Inst()};
    auto& store{*shader.Emit(Opcode::WriteStorage64, {Value{0U}, none, none}).Inst()};
    auto& atomic{*shader.Emit(Opcode::StorageAtomicIAdd32, {Value{2U}, none, none}).Inst()};
    auto& cbuf{*shader.Emit(Opcode::GetCbufU32, {Value{1U}, Value{0U}}).Inst()};

    const Shader::Optimization::JoinedDescriptors joined{
        .texture_buffers = {5},
        .image_buffers = {6},
        .textures = {7, 8},
        .images = {9, 10},
    };
    Shader::Optimization::RemapTextureDescriptors(shader.program, joined);
    const std::array<u32, 3> bindings{3, 4, 5};
    Shader::Optimization::RemapStorageBindings(shader.program, bindings);

    const auto descriptor_index = [](const IR::Inst& inst) -> u32 {
        return inst.Flags<IR::TextureInstInfo>().descriptor_index;
    };
    CHECK(descriptor_index(texel_fetch) == 5);
    CHECK(descriptor_index(sample) == 8);
    CHECK(descriptor_index(texel_read) == 6);
    CHECK(descriptor_index(image_write) == 10);
    CHECK(descriptor_index(image_atomic) == 9);
    CHECK(texture_scaled.Arg(0).U32() == 8);
    CHECK(image_scaled.Arg(0).U32() == 10);
    CHECK(load.Arg(0).U32() == 4);
    CHECK(store.Arg(0).U32() == 3);
    CHECK(atomic.Arg(0).U32() == 5);
    // A constant buffer index is no storage buffer binding.
    CHECK(cbuf.Arg(0).U32() == 1);
}

TEST_CASE("Texture arrays that become distinct descriptors share the cap",
          "[video_core][texture_handles]") {
    // One table of textures sampled with two samplers: two descriptors, so two arrays, which the
    // third sample (with the first sampler) doesn't add to.
    HandleProgram shader;
    shader.env.cbuf_values = {{{6, 0}, 0x123}, {{2, 0x570}, 0x24000000}, {{2, 0x580}, 0x24000000}};
    shader.env.expected_handle = 0x24000123;
    const Value offset{shader.Emit(Opcode::ShiftLeftLogical32, {shader.Storage(0), Value{4U}})};
    const Value texture{shader.Emit(Opcode::GetCbufU32, {Value{6U}, offset})};
    std::vector<IR::Inst*> samples;
    for (const u32 sampler_offset : {0x570U, 0x580U, 0x570U}) {
        const Value sampler{shader.Emit(Opcode::GetCbufU32, {Value{2U}, Value{sampler_offset}})};
        samples.push_back(&shader.Sample(shader.Emit(Opcode::BitwiseOr32, {texture, sampler})));
    }
    Shader::HostTranslateInfo host;
    host.ApplyDescriptorLimitPolicy();
    host.max_per_stage_descriptor_sampled_images = 16;
    host.max_descriptor_set_sampled_images = 16;
    Shader::Optimization::TexturePass(shader.env, shader.program, host);

    const auto& descriptors{shader.program.info.texture_descriptors};
    REQUIRE(descriptors.size() == 2);
    CHECK(descriptors[0].secondary_cbuf_offset != descriptors[1].secondary_cbuf_offset);
    for (const auto& descriptor : descriptors) {
        CHECK(descriptor.count == 8);
    }
    CHECK(samples[0]->Flags<IR::TextureInstInfo>().descriptor_index ==
          samples[2]->Flags<IR::TextureInstInfo>().descriptor_index);
}

TEST_CASE("A size query of a table shares the texture array of its sample",
          "[video_core][texture_handles]") {
    // The size query carries no type until the pass gives it the sample's: one descriptor, so one
    // array, which takes the whole budget. A 3D sample of the table adds a second array.
    for (const bool volume : {false, true}) {
        CAPTURE(volume);
        HandleProgram shader;
        const LightTable table{shader};
        auto& sample{shader.Sample(table.handle)};
        IR::IREmitter ir{*shader.insertion_block};
        auto& query{*ir.ImageQueryDimension(table.handle, ir.Imm32(0), ir.Imm1(true)).Inst()};
        if (volume) {
            shader.Sample(table.handle, Shader::TextureType::Color3D);
        }
        Shader::HostTranslateInfo host;
        host.support_handle_table_arrays = true;
        host.ApplyDescriptorLimitPolicy();
        host.max_per_stage_descriptor_sampled_images = 16;
        host.max_descriptor_set_sampled_images = 16;
        Shader::Optimization::TexturePass(shader.env, shader.program, host);

        const auto& descriptors{shader.program.info.texture_descriptors};
        REQUIRE(descriptors.size() == (volume ? 2U : 1U));
        for (const auto& descriptor : descriptors) {
            CHECK(descriptor.count == (volume ? 8U : 16U));
        }
        if (!volume) {
            CHECK(query.Flags<IR::TextureInstInfo>().descriptor_index ==
                  sample.Flags<IR::TextureInstInfo>().descriptor_index);
        }
    }
}

TEST_CASE("Storage handle words are read from the host-aligned buffer base",
          "[video_core][texture_handles]") {
    // The program's storage offsets are relative to the buffer address aligned down to the host
    // storage alignment (StorageOffset), where the buffer cache binds the buffer.
    constexpr GPUVAddr cbuf = 0x1000;
    HandleTestMemory memory;
    memory.words[cbuf + 0x10] = 0x2008; // the storage buffer address, 8 bytes past 16
    memory.words[cbuf + 0x14] = 0;
    memory.words[0x2008] = 0x11; // the handle the shader reads
    memory.words[0x2010] = 0x22;

    Shader::Info info;
    info.storage_buffers_descriptors.push_back({.cbuf_index = 0, .cbuf_offset = 0x10, .count = 1, .is_written = false});
    // Offset 8 from the base aligned to 16, as StorageOffset gives it for a read at 0x2008.
    info.handle_programs.push_back({static_cast<u32>(Shader::HandleOp::Immediate), 8U,
                                    static_cast<u32>(Shader::HandleOp::Storage), 0U});
    const auto cbuf_address = [](u32 index) -> GPUVAddr { return index == 0 ? cbuf : 0; };
    CHECK(VideoCommon::EvaluateTextureHandle(info, 0, memory, cbuf_address, 16) == 0x11U);
    CHECK(VideoCommon::EvaluateTextureHandle(info, 0, memory, cbuf_address, 4) == 0x22U);
    CHECK(VideoCommon::EvaluateTextureHandle(info, 0, memory, cbuf_address, 0) == 0x22U);

    SECTION("Indirect buffers align the address read from the table, not the table") {
        // The constant buffer points at a table that is not aligned. The buffer address is read
        // from the table entry at its exact address, then aligned down.
        memory.words[cbuf + 0x10] = 0x3004;
        memory.words[0x3004 + 0x8] = 0x2008;
        memory.words[0x3004 + 0xc] = 0;
        info.storage_buffers_descriptors[0].indirect_offset = 0x8;
        CHECK(VideoCommon::EvaluateTextureHandle(info, 0, memory, cbuf_address, 16) == 0x11U);
        CHECK(VideoCommon::EvaluateTextureHandle(info, 0, memory, cbuf_address, 4) == 0x22U);
    }
}

TEST_CASE("Handle table support distinguishes cached environment reads",
          "[video_core][texture_handles]") {
    Shader::HostTranslateInfo host;
    const u32 without_tables{host.EnvironmentReadProperties()};
    host.support_handle_table_arrays = true;
    CHECK(host.EnvironmentReadProperties() == (without_tables | (1U << 9)));
}

TEST_CASE("Task and mesh texture arrays share the compute stage budget",
          "[video_core][texture_handles]") {
    // Each guest stage fits by itself; their arrays, texel buffers and auxiliary output buffers
    // together must fit one host compute stage. A fragment stage's textures are outside it.
    for (const bool sampler_limited : {false, true}) {
        CAPTURE(sampler_limited);
        std::array<HandleProgram, 2> stages;
        for (HandleProgram& shader : stages) {
            const LightTable table{shader};
            shader.Sample(table.handle);
            shader.Run();
            shader.program.info.constant_buffer_descriptors.push_back({.index = 0, .count = 1});
            shader.program.info.storage_buffers_descriptors.push_back({.count = 1});
        }
        stages[0].program.info.texture_buffer_descriptors.push_back({.count = 1});
        Shader::HostTranslateInfo host;
        host.ApplyDescriptorLimitPolicy();
        host.max_per_stage_resources = 21;
        host.max_per_stage_descriptor_sampled_images = 32;
        host.max_per_stage_descriptor_samplers = sampler_limited ? 8 : 32;
        const std::array programs{&stages[0].program, &stages[1].program};
        // Four auxiliary buffers, four cbuf/ssbo resources and a texel buffer leave 12 textures.
        Shader::Optimization::LimitSharedStageSampledTextureArrays(programs, host, 4);
        for (const auto& shader : stages) {
            CHECK(shader.program.info.texture_descriptors.front().count ==
                  (sampler_limited ? 4U : 6U));
        }
        host.max_per_stage_resources = 10; // only one texture slot for two arrays
        REQUIRE_THROWS(
            Shader::Optimization::LimitSharedStageSampledTextureArrays(programs, host, 4));
    }
}

TEST_CASE("Joined storage descriptors retain the bounds of both halves' writes",
          "[video_core][texture_handles]") {
    Shader::Info base;
    Shader::Info source;
    base.storage_buffers_descriptors.push_back(
        {.cbuf_index = 0, .cbuf_offset = 0x10, .count = 1, .is_written = false});
    source.storage_buffers_descriptors.push_back(
        {.cbuf_index = 0, .cbuf_offset = 0x10, .count = 1, .is_written = true});
    source.storage_buffers_descriptors.front().write_extent = {.bounded = true, .const_end = 32};
    Shader::Optimization::JoinStorageInfo(base, source);
    REQUIRE(base.storage_buffers_descriptors.size() == 1);
    CHECK(base.storage_buffers_descriptors.front().is_written);
    CHECK(base.storage_buffers_descriptors.front().write_extent.bounded);
    CHECK(base.storage_buffers_descriptors.front().write_extent.const_end == 32);
    source.storage_buffers_descriptors.front().write_extent.const_end = 64;
    Shader::Optimization::JoinStorageInfo(base, source);
    CHECK(base.storage_buffers_descriptors.front().write_extent.const_end == 64);
    source.storage_buffers_descriptors.front().write_extent = {};
    Shader::Optimization::JoinStorageInfo(base, source);
    CHECK_FALSE(base.storage_buffers_descriptors.front().write_extent.bounded);
}

TEST_CASE("A texture handle word that holds a storage buffer address is not a handle",
          "[video_core][texture_handles]") {
    Shader::Info info;
    info.storage_buffers_descriptors.push_back({.cbuf_index = 0, .cbuf_offset = 0x520, .count = 1, .is_written = false});
    Shader::TextureDescriptor desc{};
    desc.cbuf_index = 0;
    desc.cbuf_offset = 0x520;
    desc.count = 1;
    desc.size_shift = 3;
    CHECK(VideoCommon::HandleIsStoragePointer(info, desc, 0));
    desc.cbuf_offset = 0x524; // the address's upper word
    CHECK(VideoCommon::HandleIsStoragePointer(info, desc, 0));
    desc.cbuf_offset = 0x528;
    CHECK_FALSE(VideoCommon::HandleIsStoragePointer(info, desc, 0));
    desc.cbuf_offset = 0x518;
    CHECK(VideoCommon::HandleIsStoragePointer(info, desc, 1)); // the second element
    desc.cbuf_offset = 0x520;
    desc.cbuf_index = 2;
    CHECK_FALSE(VideoCommon::HandleIsStoragePointer(info, desc, 0));
    desc.cbuf_index = 0;
    desc.handle_program = 0; // computed for each draw: a real handle
    CHECK_FALSE(VideoCommon::HandleIsStoragePointer(info, desc, 0));
}

TEST_CASE("A handle word the translation saw dereferenced is not a handle without a storage buffer",
          "[video_core][texture_handles]") {
    const Shader::Info info;
    Shader::TextureDescriptor desc{};
    desc.cbuf_index = 0;
    desc.cbuf_offset = 0x520;
    desc.count = 1;
    desc.size_shift = 3;
    CHECK_FALSE(VideoCommon::HandleIsStoragePointer(info, desc, 0));
    desc.handle_is_pointer_word = true;
    CHECK(VideoCommon::HandleIsStoragePointer(info, desc, 0));
    desc.has_secondary = true; // an address built from two words
    CHECK(VideoCommon::HandleIsStoragePointer(info, desc, 0));
    desc.handle_program = 0;
    CHECK_FALSE(VideoCommon::HandleIsStoragePointer(info, desc, 0));
}

TEST_CASE("A constant buffer table with a negative displacement and split-multiply index becomes a "
          "handle table",
          "[video_core][texture_handles]") {
    HandleProgram shader;
    const Value mask{shader.Emit(Opcode::GetRegister, {Value{IR::Reg::R0}})};
    const Value rev{shader.Emit(Opcode::BitReverse32, {mask})};
    const Value msb{shader.Emit(Opcode::FindUMsb32, {rev})};
    const Value cbuf_base{shader.Emit(Opcode::GetCbufU32, {Value{3U}, Value{0x7cU}})};
    const Value neg_base{shader.Emit(Opcode::INeg32, {cbuf_base})};
    const Value idx{shader.Add(msb, neg_base)};
    const Value lo{shader.Emit(Opcode::BitFieldUExtract, {idx, Value{0U}, Value{16U}})};
    const Value lo_mul{shader.Emit(Opcode::IMul32, {lo, Value{144U}})};
    const Value lo_add{shader.Add(lo_mul, Value{240U})};
    const Value hi{shader.Emit(Opcode::BitFieldUExtract, {idx, Value{16U}, Value{16U}})};
    const Value hi_mul{shader.Emit(Opcode::IMul32, {hi, Value{144U}})};
    const Value hi_shl{shader.Emit(Opcode::ShiftLeftLogical32, {hi_mul, Value{16U}})};
    const Value sum{shader.Add(hi_shl, lo_add)};
    const Value displaced{shader.Add(sum, Value{0xfffffff0U})};
    const Value handle{shader.Emit(Opcode::GetCbufU32, {Value{3U}, displaced})};
    auto& sample{shader.Sample(handle)};
    shader.Run();

    REQUIRE(shader.program.info.texture_descriptors.size() == 1);
    const auto& descriptor{shader.Descriptor(sample)};
    REQUIRE(descriptor.handle_program < shader.program.info.handle_programs.size());
    CHECK(descriptor.count == 64);
    for (const u32 element : {0U, 1U, 2U, 63U}) {
        const auto result{Shader::EvaluateHandleProgram(
            shader.program.info.handle_programs[descriptor.handle_program],
            [](u32 bank, u32 offset) -> u32 {
                REQUIRE(bank == 3U);
                return 0x2000U + offset;
            },
            [](u32, u32) -> u32 { throw std::logic_error("Unexpected evaluator storage read"); },
            element)};
        REQUIRE(result.has_value());
        CHECK(*result == 0x2000U + element * 144U + 224U);
    }
    REQUIRE_FALSE(sample.Arg(0).IsEmpty());
    const IR::Inst* const selection{sample.Arg(0).InstRecursive()};
    REQUIRE(selection->GetOpcode() == Opcode::UMin32);
    CHECK(selection->Arg(0).Resolve() == idx.Resolve());
    CHECK(selection->Arg(1).U32() == 63U);
}

namespace {
// A handle built under one predicate in a chain of if/merge blocks, as the native lighting
// shader does: the offset is shifted only inside the conditional block, and the texture load,
// combine and sample merge the computed value with distinct old register values.
struct PredicatedHandleProgram {
    HandleProgram shader;
    Shader::ObjectPool<IR::Block> block_pool{16};
    IR::Block* entry;
    IR::Block* offset_body;
    IR::Block* offset_merge;
    IR::Block* tex_body;
    IR::Block* tex_merge;
    IR::Block* sampler_body;
    IR::Block* sampler_merge;
    IR::Block* handle_body;
    IR::Block* handle_merge;
    IR::Block* sample_body;
    IR::Block* sample_merge;
    Value offset;
    Value texture;
    Value sampler;
    Value handle;
    IR::Inst* sample{};

    PredicatedHandleProgram(u32 displacement, bool guarded_sampler, bool unrelated_predicate,
                             u32 shift = 3) {
        const auto make = [this] { return block_pool.Create(shader.pool); };
        entry = make();
        offset_body = make();
        offset_merge = make();
        tex_body = make();
        tex_merge = make();
        sampler_body = make();
        sampler_merge = make();
        handle_body = make();
        handle_merge = make();
        sample_body = make();
        sample_merge = make();

        shader.insertion_block = entry;
        const Value old_offset{shader.Emit(Opcode::GetRegister, {Value{IR::Reg::R1}})};
        const Value old_texture{shader.Emit(Opcode::GetRegister, {Value{IR::Reg::R2}})};
        const Value old_sampler{shader.Emit(Opcode::GetRegister, {Value{IR::Reg::R4}})};
        const Value old_handle{shader.Emit(Opcode::GetRegister, {Value{IR::Reg::R3}})};
        const Value index{shader.Emit(Opcode::GetRegister, {Value{IR::Reg::R0}})};
        const Value predicate{shader.Emit(Opcode::INotEqual, {index, Value{0U}})};
        const Value other{shader.Emit(Opcode::INotEqual, {index, Value{1U}})};
        shader.Emit(Opcode::ConditionRef, {predicate});
        entry->AddBranch(offset_body);
        entry->AddBranch(offset_merge);

        shader.insertion_block = offset_body;
        const Value element = shift == 4 ? shader.Emit(Opcode::FindUMsb32, {index}) : index;
        const Value shifted{shader.Emit(Opcode::ShiftLeftLogical32, {element, Value{shift}})};
        offset_body->AddBranch(offset_merge);

        shader.insertion_block = offset_merge;
        offset = shader.Emit(Opcode::Phi);
        offset.Inst()->SetFlags(IR::Type::U32);
        offset.Inst()->AddPhiOperand(entry, old_offset);
        offset.Inst()->AddPhiOperand(offset_body, shifted);
        shader.Emit(Opcode::ConditionRef, {predicate});
        offset_merge->AddBranch(tex_body);
        offset_merge->AddBranch(tex_merge);

        shader.insertion_block = tex_body;
        const Value address{displacement == 0 ? offset
                                              : shader.Add(offset, Value{displacement})};
        const Value loaded{shader.Emit(Opcode::GetCbufU32, {Value{4U}, address})};
        tex_body->AddBranch(tex_merge);

        shader.insertion_block = tex_merge;
        texture = shader.Emit(Opcode::Phi);
        texture.Inst()->SetFlags(IR::Type::U32);
        texture.Inst()->AddPhiOperand(offset_merge, old_texture);
        texture.Inst()->AddPhiOperand(tex_body, loaded);
        shader.Emit(Opcode::ConditionRef, {predicate});

        if (guarded_sampler) {
            tex_merge->AddBranch(sampler_body);
            tex_merge->AddBranch(sampler_merge);
            shader.insertion_block = sampler_body;
            const Value sampler_load{shader.Emit(Opcode::GetCbufU32, {Value{0U}, Value{0xc8U}})};
            sampler_body->AddBranch(sampler_merge);
            shader.insertion_block = sampler_merge;
            sampler = shader.Emit(Opcode::Phi);
            sampler.Inst()->SetFlags(IR::Type::U32);
            sampler.Inst()->AddPhiOperand(tex_merge, old_sampler);
            sampler.Inst()->AddPhiOperand(sampler_body, sampler_load);
            shader.Emit(Opcode::ConditionRef, {predicate});
            sampler_merge->AddBranch(handle_body);
            sampler_merge->AddBranch(handle_merge);
        } else {
            tex_merge->AddBranch(handle_body);
            tex_merge->AddBranch(handle_merge);
        }

        shader.insertion_block = handle_body;
        if (!guarded_sampler) {
            sampler = shader.Emit(Opcode::GetCbufU32, {Value{0U}, Value{0xc8U}});
        }
        const Value combined{shader.Emit(Opcode::BitwiseOr32, {texture, sampler})};
        handle_body->AddBranch(handle_merge);

        shader.insertion_block = handle_merge;
        handle = shader.Emit(Opcode::Phi);
        handle.Inst()->SetFlags(IR::Type::U32);
        handle.Inst()->AddPhiOperand(guarded_sampler ? sampler_merge : tex_merge, old_handle);
        handle.Inst()->AddPhiOperand(handle_body, combined);
        shader.Emit(Opcode::ConditionRef, {unrelated_predicate ? other : predicate});
        handle_merge->AddBranch(sample_body);
        handle_merge->AddBranch(sample_merge);

        shader.insertion_block = sample_body;
        sample = &shader.Sample(handle, Shader::TextureType::Color3D);
        sample_body->AddBranch(sample_merge);

        // Post order from the entry block, with the entry last, for dominance.
        std::vector<IR::Block*> post_order;
        std::map<IR::Block*, bool> visited;
        const auto visit = [&](const auto& self, IR::Block* block) -> void {
            if (!visited.emplace(block, true).second) {
                return;
            }
            for (IR::Block* const successor : block->ImmSuccessors()) {
                self(self, successor);
            }
            post_order.push_back(block);
        };
        visit(visit, entry);
        std::vector<IR::Block*> blocks;
        const std::array all{entry, offset_body, offset_merge, tex_body, tex_merge, sampler_body,
                             sampler_merge, handle_body, handle_merge, sample_body, sample_merge};
        for (IR::Block* const block : all) {
            if (visited.contains(block)) {
                blocks.push_back(block);
            }
        }
        shader.program.blocks = std::move(blocks);
        shader.program.post_order_blocks = std::move(post_order);
    }
};
} // namespace

TEST_CASE("A predicated shift and cbuf handle keeps its indexed descriptor array",
          "[video_core][texture_handles]") {
    SECTION("Guarded bit index uses a 16-byte stride") {
        PredicatedHandleProgram fixture{8, false, false, 4};
        fixture.shader.env.cbuf_values = {{{4, 8}, 0x123}, {{0, 0xc8}, 0x24000000}};
        fixture.shader.env.expected_handle = 0x24000123;
        fixture.shader.Run();
        const auto& descriptor{fixture.shader.Descriptor(*fixture.sample)};
        CHECK(descriptor.size_shift == 4U);
        CHECK(descriptor.count == 32U);
        const auto* selection = fixture.sample->Arg(0).InstRecursive();
        REQUIRE(selection->GetOpcode() == Opcode::UMin32);
        const auto* element = selection->Arg(0).InstRecursive();
        REQUIRE(element->GetOpcode() == Opcode::ShiftRightLogical32);
        CHECK(element->Arg(1).U32() == 4U);
        CHECK(element->Arg(0).Resolve() == fixture.offset.Resolve());
    }
    // Offsets are bytes: displacement 0 has a bare Phi offset, 8 and 16 an added constant.
    for (const u32 displacement : {0U, 8U, 16U}) {
        CAPTURE(displacement);
        PredicatedHandleProgram fixture{displacement, false, false};
        fixture.shader.env.cbuf_values = {{{4, displacement}, 0x123}, {{0, 0xc8}, 0x24000000}};
        fixture.shader.env.expected_handle = 0x24000123;
        fixture.shader.Run();
        auto& sample{*fixture.sample};
        const auto& descriptor{fixture.shader.Descriptor(sample)};
        CHECK(descriptor.handle_program == ~0U);
        CHECK(descriptor.cbuf_index == 4U);
        CHECK(descriptor.cbuf_offset == displacement);
        CHECK(descriptor.count > 1);
        CHECK(descriptor.size_shift == 3U);
        CHECK(descriptor.has_secondary);
        CHECK(descriptor.secondary_cbuf_index == 0U);
        CHECK(descriptor.secondary_cbuf_offset == 0xc8U);
        CHECK(descriptor.secondary_shift_left == 0U);
        REQUIRE_FALSE(sample.Arg(0).IsEmpty());
        const IR::Inst* const selection{sample.Arg(0).InstRecursive()};
        REQUIRE(selection->GetOpcode() == Opcode::UMin32);
        const IR::Inst* const element{selection->Arg(0).InstRecursive()};
        REQUIRE(element->GetOpcode() == Opcode::ShiftRightLogical32);
        CHECK(element->Arg(1).U32() == 3U);
        CHECK(element->Arg(0).Resolve() == fixture.offset.Resolve());
        CHECK(selection->Arg(1).U32() == descriptor.count - 1);
    }
}

TEST_CASE("A guarded sampler load keeps the indexed handle array",
          "[video_core][texture_handles]") {
    for (const bool guarded : {false, true}) {
        CAPTURE(guarded);
        PredicatedHandleProgram fixture{0, guarded, false};
        fixture.shader.env.cbuf_values = {{{4, 0}, 0x123}, {{0, 0xc8}, 0x24000000}};
        fixture.shader.env.expected_handle = 0x24000123;
        fixture.shader.Run();
        const auto& descriptor{fixture.shader.Descriptor(*fixture.sample)};
        CHECK(descriptor.handle_program == ~0U);
        CHECK(descriptor.cbuf_index == 4U);
        CHECK(descriptor.cbuf_offset == 0U);
        CHECK(descriptor.count > 1);
        CHECK(descriptor.size_shift == 3U);
        CHECK(descriptor.has_secondary);
        CHECK(descriptor.secondary_cbuf_index == 0U);
        CHECK(descriptor.secondary_cbuf_offset == 0xc8U);
    }
}

TEST_CASE("An unguarded shifted cbuf handle keeps its descriptor array",
          "[video_core][texture_handles]") {
    HandleProgram shader;
    shader.env.cbuf_values = {{{4, 0}, 0x123}, {{0, 0xc8}, 0x24000000}};
    shader.env.expected_handle = 0x24000123;
    const Value offset{shader.Emit(Opcode::ShiftLeftLogical32, {shader.Storage(0), Value{3U}})};
    const Value texture{shader.Emit(Opcode::GetCbufU32, {Value{4U}, offset})};
    const Value sampler{shader.Emit(Opcode::GetCbufU32, {Value{0U}, Value{0xc8U}})};
    auto& sample{shader.Sample(shader.Emit(Opcode::BitwiseOr32, {texture, sampler}),
                               Shader::TextureType::Color3D)};
    shader.Run();
    const auto& descriptor{shader.Descriptor(sample)};
    CHECK(descriptor.handle_program == ~0U);
    CHECK(descriptor.cbuf_index == 4U);
    CHECK(descriptor.cbuf_offset == 0U);
    CHECK(descriptor.count > 1);
    CHECK(descriptor.size_shift == 3U);
    CHECK(descriptor.has_secondary);
    CHECK(descriptor.secondary_cbuf_index == 0U);
    CHECK(descriptor.secondary_cbuf_offset == 0xc8U);
}

TEST_CASE("A predicate that does not guard the sample does not unwrap its Phi offset",
          "[video_core][texture_handles]") {
    PredicatedHandleProgram fixture{0, false, true};
    fixture.shader.env.cbuf_values = {{{4, 0}, 0x123}, {{0, 0xc8}, 0x24000000}};
    fixture.shader.env.expected_handle = 0x24000000;
    fixture.shader.Run();
    const auto& descriptor{fixture.shader.Descriptor(*fixture.sample)};
    // The bank 4 array is not proven under this predicate: keep the safe static word.
    CHECK(descriptor.cbuf_index == 0U);
    CHECK(descriptor.cbuf_offset == 0xc8U);
    CHECK(descriptor.count == 1U);
    CHECK_FALSE(descriptor.has_secondary);
    CHECK(fixture.sample->Arg(0).IsEmpty());
}

TEST_CASE("CbufBinding bounds-checks constant buffer handle reads",
          "[video_core][texture_handles]") {
    constexpr GPUVAddr cbuf = 0x4000;
    constexpr u32 cbuf_size = 512;
    HandleTestMemory memory;
    memory.words[cbuf + 224] = 0x111U;
    memory.words[cbuf + 368] = 0x222U;
    Shader::Info info;
    using Op = Shader::HandleOp;
    // cbuf3[Index * 144 + 224]: elements 0 and 1 are in bounds, 2 (offset 512) and 3 are not.
    info.handle_programs.push_back({static_cast<u32>(Op::Index), static_cast<u32>(Op::Immediate),
                                    144U, static_cast<u32>(Op::Mul),
                                    static_cast<u32>(Op::Immediate), 224U,
                                    static_cast<u32>(Op::Add), static_cast<u32>(Op::CbufDynamic),
                                    3U});
    const auto cbuf_binding = [](u32 index) -> VideoCommon::CbufBinding {
        return index == 3U ? VideoCommon::CbufBinding{cbuf, cbuf_size} : VideoCommon::CbufBinding{};
    };
    const auto read_u32 = [&memory](GPUVAddr addr) -> u32 {
        REQUIRE(addr >= cbuf);
        REQUIRE(addr <= cbuf + cbuf_size - sizeof(u32));
        return memory.Read<u32>(addr);
    };
    const auto storage_base = [](u32) -> GPUVAddr { return 0; };
    std::vector<u32> handles;
    VideoCommon::EvaluateTextureHandles(info, 0, memory, cbuf_binding, 0, 4,
                                        [&handles](u32, u32 h) { handles.push_back(h); });
    CHECK(handles == std::vector<u32>{0x111U, 0x222U, 0U, 0U});
    handles.clear();
    VideoCommon::EvaluateTextureHandlesCached(info, 0, cbuf_binding, read_u32, storage_base, 4,
                                              [&handles](u32, u32 h) { handles.push_back(h); });
    CHECK(handles == std::vector<u32>{0x111U, 0x222U, 0U, 0U});
    CHECK(VideoCommon::EvaluateTextureHandle(info, 0, memory, cbuf_binding, 0, 1) == 0x222U);
    CHECK(VideoCommon::EvaluateTextureHandle(info, 0, memory, cbuf_binding, 0, 2) == 0U);
    CHECK(VideoCommon::EvaluateTextureHandleCached(info, 0, cbuf_binding, read_u32, storage_base,
                                                   2) == 0U);
}

TEST_CASE("TexturePass tracks CompositeExtractU32x2 elements from GetCbufU32x2",
          "[video_core][texture_handles]") {
    HandleProgram fixture;
    // Minecraft Switch 2: ULDC.64 UR4, c[29][0x0] loads sampler at 0x500 and TIC at 0x504,
    // then ULOP3 ORs word 1 with word 0.
    fixture.env.cbuf_values = {
        {{17, 0x500}, 0x00500000U},
        {{17, 0x504}, 0x0000004fU},
    };
    fixture.env.expected_handle = 0x0050004fU;
    const Value pair{fixture.Emit(Opcode::GetCbufU32x2, {Value{17U}, Value{0x500U}})};
    const Value word0{fixture.Emit(Opcode::CompositeExtractU32x2, {pair, Value{0U}})};
    const Value word1{fixture.Emit(Opcode::CompositeExtractU32x2, {pair, Value{1U}})};
    const Value combined{fixture.Emit(Opcode::BitwiseOr32, {word1, word0})};
    const IR::Inst& sample{fixture.Sample(combined)};
    fixture.Run();
    const auto& desc{fixture.Descriptor(sample)};
    CHECK(desc.has_secondary);
    CHECK(desc.cbuf_index == 17U);
    CHECK(desc.cbuf_offset == 0x500U);
    CHECK(desc.secondary_cbuf_index == 17U);
    CHECK(desc.secondary_cbuf_offset == 0x504U);
    CHECK(fixture.env.format_reads == 1U);
}

TEST_CASE("CbufBinding inline data and bindless cbuf storage base decode correctly",
          "[video_core][texture_handles]") {
    std::array<u32, 4> root_words{0x055a7010U, 0x00020000U, 0x00000077U, 0U};
    HandleTestMemory memory;
    // Decoded GPU VA is (0x00020000_055a7010 & 0x1fffffffffff) << 4 = 0x55a70100.
    memory.words[0x55a70110ULL] = 0x0030002aU;

    Shader::Info info;
    info.storage_buffers_descriptors.push_back({
        .cbuf_index = 17,
        .cbuf_offset = 0,
        .count = 1,
        .is_written = false,
        .indirect_offset = ~0U,
        .write_extent = {},
        .is_bindless_cbuf = true,
    });
    const auto cbuf_binding = [&root_words](u32 index) -> VideoCommon::CbufBinding {
        if (index == 17U) {
            return VideoCommon::CbufBinding{0, static_cast<u32>(sizeof(root_words)),
                                            reinterpret_cast<const u8*>(root_words.data())};
        }
        return VideoCommon::CbufBinding{};
    };
    const GPUVAddr base =
        VideoCommon::StorageBufferBase(info, 0, memory, cbuf_binding, 16);
    CHECK(base == 0x55a70100ULL);
    CHECK(VideoCommon::ReadCbufValue<u32>(cbuf_binding, 17, 8, [](GPUVAddr) -> u32 {
              throw std::logic_error("Unexpected guest memory read");
          }) == 0x00000077U);
}

TEST_CASE("A loop's handle read as half of a pair after its use is refused as a word is",
          "[video_core][texture_handles]") {
    // The latch takes the next handle from an element of a 64-bit read at an index, and the entry
    // from a 32-bit read, or leaves it undefined. The tracked address is the element's, with the
    // pair's index, which comes after the use.
    const u32 element{GENERATE(0U, 1U)};
    const bool storage_index{GENERATE(false, true)};
    const bool entry_handle{GENERATE(false, true)};
    CAPTURE(element, storage_index, entry_handle);
    HandleProgram shader;
    shader.pair_element = element;
    shader.entry_handle = entry_handle;
    const auto& info{shader.program.info};
    SECTION("image write") {
        const IR::Inst& write{
            UseLoopCarriedHandle(shader, 160, storage_index, [&](Value handle) -> IR::Inst& {
                return AccessImage(shader, Opcode::BindlessImageWrite, handle);
            })};
        shader.Run();
        CHECK(write.GetOpcode() == Opcode::Void);
        CHECK(info.image_descriptors.empty());
        CHECK(info.handle_programs.empty());
    }
    SECTION("image atomic") {
        IR::Inst& atomic{
            UseLoopCarriedHandle(shader, 160, storage_index, [&](Value handle) -> IR::Inst& {
                return AccessImage(shader, Opcode::BindlessImageAtomicIAdd32, handle);
            })};
        shader.Run();
        CHECK(Value{&atomic}.Resolve() == Value{0U});
        CHECK(info.image_descriptors.empty());
        CHECK(info.handle_programs.empty());
    }
    SECTION("sample") {
        const IR::Inst& sample{SampleLoopCarriedHandle(shader, 160, storage_index)};
        shader.Run();
        const auto& descriptor{shader.Descriptor(sample)};
        CHECK(descriptor.count == 1);
        CHECK(sample.Arg(0).IsEmpty());
        if (entry_handle || storage_index) {
            // A word for each draw: the entry's, or the one the storage buffer indexes.
            CHECK(descriptor.handle_program == 0);
        } else {
            // The index is not computable: the table's first element.
            CHECK(descriptor.handle_program == ~0U);
            CHECK(descriptor.cbuf_index == 2);
            CHECK(descriptor.cbuf_offset == 160 + element * 4);
        }
    }
}

TEST_CASE("A loop's handle read as half of a pair after its use emits SPIR-V",
          "[video_core][texture_handles]") {
    // The backend had no value for the pair's index where the handle is used, and Sirit aborted.
    const Opcode opcode{GENERATE(Opcode::BindlessImageSampleExplicitLod, Opcode::BindlessImageWrite,
                                 Opcode::BindlessImageAtomicIAdd32)};
    const u32 element{GENERATE(0U, 1U)};
    const bool entry_handle{GENERATE(false, true)};
    const bool invocation_index{GENERATE(false, true)};
    CAPTURE(opcode, element, entry_handle, invocation_index);
    HandleProgram shader;
    shader.pair_element = element;
    shader.entry_handle = entry_handle;
    const std::vector<u32> code{EmitDoWhileLoop(shader, invocation_index, [&](Value handle) {
        if (opcode == Opcode::BindlessImageSampleExplicitLod) {
            shader.Sample(handle);
        } else {
            AccessImage(shader, opcode, handle);
        }
    })};
    CHECK(code.size() > 5);
}
