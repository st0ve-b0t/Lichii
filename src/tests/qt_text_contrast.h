// SPDX-FileCopyrightText: Copyright 2026 Lichii Project
// SPDX-License-Identifier: GPL-3.0-or-later

#pragma once

#include <algorithm>
#include <cmath>
#include <map>

#include <QImage>
#include <QPixmap>
#include <QWidget>

// The WCAG contrast between the background of `widget` and the pixel that differs most from it.
inline double TextContrast(QWidget& window, const QWidget& widget) {
    const auto luminance = [](QRgb pixel) {
        const auto channel = [](int value) {
            const double c = value / 255.0;
            return c <= 0.04045 ? c / 12.92 : std::pow((c + 0.055) / 1.055, 2.4);
        };
        return 0.2126 * channel(qRed(pixel)) + 0.7152 * channel(qGreen(pixel)) +
               0.0722 * channel(qBlue(pixel));
    };
    const QImage image =
        window.grab(QRect(widget.mapTo(&window, QPoint()), widget.size())).toImage();
    std::map<QRgb, int> pixels;
    for (int y = 0; y < image.height(); ++y) {
        for (int x = 0; x < image.width(); ++x) {
            ++pixels[image.pixel(x, y)];
        }
    }
    const double background = luminance(
        std::ranges::max_element(pixels, {}, [](const auto& entry) { return entry.second; })->first);
    double contrast = 1.0;
    for (const auto& [pixel, count] : pixels) {
        const double other = luminance(pixel);
        contrast = std::max(contrast, (std::max(other, background) + 0.05) /
                                          (std::min(other, background) + 0.05));
    }
    return contrast;
}
