// SPDX-FileCopyrightText: Copyright 2026 Eglantine Emulator Project
// SPDX-License-Identifier: GPL-3.0-or-later

#version 460 core

// A Catmull-Rom kernel as wide as the reduction, so no pixel of the picture is skipped.

layout(location = 0) in vec2 frag_tex_coord;
layout(location = 0) out vec4 color;
layout(binding = 0) uniform sampler2D color_texture;

struct ScreenRectVertex {
    vec2 position;
    vec2 tex_coord;
};
layout(push_constant) uniform PushConstants {
    mat4 modelview_matrix;
    ScreenRectVertex vertices[4];
};

float CatmullRom(float x) {
    x = abs(x);
    if (x < 1.0) {
        return (1.5 * x - 2.5) * x * x + 1.0;
    }
    if (x < 2.0) {
        return ((-0.5 * x + 2.5) * x - 4.0) * x + 2.0;
    }
    return 0.0;
}

void main() {
    vec2 image_size = vec2(textureSize(color_texture, 0));
    vec2 crop_begin = vertices[0].tex_coord * image_size;
    vec2 crop_end = vertices[3].tex_coord * image_size;
    vec2 centre = frag_tex_coord * image_size;
    vec2 scale =
        max(abs(crop_end - crop_begin) / (vertices[3].position - vertices[0].position), vec2(1.0));
    // From 4x on, one linear sample averages two pixels a direction, for a quarter of the samples.
    vec2 stride = mix(vec2(1.0), vec2(2.0), greaterThanEqual(scale, vec2(4.0)));
    vec2 lower = min(crop_begin, crop_end) + 0.5;
    vec2 upper = max(crop_begin, crop_end) - 0.5;
    vec2 first = (floor((centre - 2.0 * scale) / stride) + 0.5) * stride;
    vec2 last = centre + 2.0 * scale;
    vec4 sum = vec4(0.0);
    float total = 0.0;
    for (float y = first.y; y < last.y; y += stride.y) {
        float row = CatmullRom((y - centre.y) / scale.y);
        for (float x = first.x; x < last.x; x += stride.x) {
            float weight = row * CatmullRom((x - centre.x) / scale.x);
            vec2 position = clamp(vec2(x, y), lower, upper) / image_size;
            sum += textureLod(color_texture, position, 0.0) * weight;
            total += weight;
        }
    }
    color = clamp(sum / total, 0.0, 1.0);
}
