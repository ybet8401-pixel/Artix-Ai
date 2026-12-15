#include <jni.h>
#include <android/bitmap.h>
#include <android/log.h>
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <vector>

#define LOG_TAG "ArtixNative"
#define LOGE(...) __android_log_print(ANDROID_LOG_ERROR, LOG_TAG, __VA_ARGS__)

namespace {
inline uint8_t clampByte(float v) {
    return static_cast<uint8_t>(std::max(0.0f, std::min(255.0f, v)));
}
} // namespace

extern "C" {

/**
 * Extracts dominant palette colors, luminance stats, and edge-density contrast
 * metrics natively in C++ from an Android Bitmap before Vision LLM refinement.
 */
JNIEXPORT jfloatArray JNICALL
Java_com_artix_studio_render_NativeImageBridge_nativeAnalyzeBitmapStats(
    JNIEnv *env,
    jobject /* thiz */,
    jobject bitmap
) {
    AndroidBitmapInfo info;
    if (AndroidBitmap_getInfo(env, bitmap, &info) != ANDROID_BITMAP_RESULT_SUCCESS) {
        return nullptr;
    }
    if (info.format != ANDROID_BITMAP_FORMAT_RGBA_8888) {
        LOGE("Unsupported bitmap format: %d", info.format);
        return nullptr;
    }

    void *pixels = nullptr;
    if (AndroidBitmap_lockPixels(env, bitmap, &pixels) != ANDROID_BITMAP_RESULT_SUCCESS) {
        return nullptr;
    }

    const uint32_t width = info.width;
    const uint32_t height = info.height;
    const uint8_t *rgba = static_cast<const uint8_t *>(pixels);
    const uint32_t stride = info.stride;

    double sumLuma = 0.0;
    double sumLumaSq = 0.0;
    double edgeEnergy = 0.0;
    uint64_t sampleCount = 0;

    // 4-quadrant average RGB for composition balance
    double qR[4] = {0}, qG[4] = {0}, qB[4] = {0};
    uint64_t qCount[4] = {0};

    const uint32_t step = std::max<uint32_t>(1, std::min(width, height) / 128);

    for (uint32_t y = 0; y < height; y += step) {
        const uint8_t *row = rgba + y * stride;
        const uint8_t *nextRow = (y + step < height) ? (rgba + (y + step) * stride) : row;
        for (uint32_t x = 0; x < width; x += step) {
            const uint32_t pxIdx = x * 4;
            const float r = row[pxIdx] / 255.0f;
            const float g = row[pxIdx + 1] / 255.0f;
            const float b = row[pxIdx + 2] / 255.0f;
            const float luma = 0.2126f * r + 0.7152f * g + 0.0722f * b;

            sumLuma += luma;
            sumLumaSq += luma * luma;
            sampleCount++;

            const int quad = (y >= height / 2 ? 2 : 0) + (x >= width / 2 ? 1 : 0);
            qR[quad] += r;
            qG[quad] += g;
            qB[quad] += b;
            qCount[quad]++;

            if (x + step < width) {
                const uint32_t rxIdx = (x + step) * 4;
                const float lumaRight = (0.2126f * row[rxIdx] + 0.7152f * row[rxIdx + 1] + 0.0722f * row[rxIdx + 2]) / 255.0f;
                const float lumaDown = (0.2126f * nextRow[pxIdx] + 0.7152f * nextRow[pxIdx + 1] + 0.0722f * nextRow[pxIdx + 2]) / 255.0f;
                edgeEnergy += std::abs(lumaRight - luma) + std::abs(lumaDown - luma);
            }
        }
    }

    AndroidBitmap_unlockPixels(env, bitmap);

    const float meanLuma = sampleCount > 0 ? static_cast<float>(sumLuma / sampleCount) : 0.0f;
    const float variance = sampleCount > 0 ? static_cast<float>((sumLumaSq / sampleCount) - (meanLuma * meanLuma)) : 0.0f;
    const float contrastStd = std::sqrt(std::max(0.0f, variance));
    const float meanEdge = sampleCount > 0 ? static_cast<float>(edgeEnergy / sampleCount) : 0.0f;

    // Return [meanLuma, contrastStd, meanEdge, q0R, q0G, q0B, ..., q3B] (15 floats)
    jfloat out[15];
    out[0] = meanLuma;
    out[1] = contrastStd;
    out[2] = meanEdge;
    for (int i = 0; i < 4; ++i) {
        const float denom = qCount[i] > 0 ? static_cast<float>(qCount[i]) : 1.0f;
        out[3 + i * 3 + 0] = static_cast<float>(qR[i]) / denom;
        out[3 + i * 3 + 1] = static_cast<float>(qG[i]) / denom;
        out[3 + i * 3 + 2] = static_cast<float>(qB[i]) / denom;
    }

    jfloatArray result = env->NewFloatArray(15);
    if (result != nullptr) {
        env->SetFloatArrayRegion(result, 0, 15, out);
    }
    return result;
}

/**
 * Converts ARGB/RGBA Android Bitmap pixels into CHW normalized float buffer [-1, 1]
 * for Tiny-SD VAE Encoder or [0, 1] normalized for SmolVLM Vision Encoder.
 */
JNIEXPORT jfloatArray JNICALL
Java_com_artix_studio_render_NativeImageBridge_nativeBitmapToNormalizedChw(
    JNIEnv *env,
    jobject /* thiz */,
    jobject bitmap,
    jboolean zeroCentered
) {
    AndroidBitmapInfo info;
    if (AndroidBitmap_getInfo(env, bitmap, &info) != ANDROID_BITMAP_RESULT_SUCCESS) {
        return nullptr;
    }
    void *pixels = nullptr;
    if (AndroidBitmap_lockPixels(env, bitmap, &pixels) != ANDROID_BITMAP_RESULT_SUCCESS) {
        return nullptr;
    }

    const uint32_t w = info.width;
    const uint32_t h = info.height;
    const uint32_t planeSize = w * h;
    std::vector<float> chw(planeSize * 3);
    const uint8_t *rgba = static_cast<const uint8_t *>(pixels);

    for (uint32_t y = 0; y < h; ++y) {
        const uint8_t *row = rgba + y * info.stride;
        for (uint32_t x = 0; x < w; ++x) {
            const uint32_t idx = y * w + x;
            const float r = row[x * 4 + 0] / 255.0f;
            const float g = row[x * 4 + 1] / 255.0f;
            const float b = row[x * 4 + 2] / 255.0f;
            if (zeroCentered) {
                chw[idx] = r * 2.0f - 1.0f;
                chw[planeSize + idx] = g * 2.0f - 1.0f;
                chw[planeSize * 2 + idx] = b * 2.0f - 1.0f;
            } else {
                chw[idx] = (r - 0.5f) / 0.5f;
                chw[planeSize + idx] = (g - 0.5f) / 0.5f;
                chw[planeSize * 2 + idx] = (b - 0.5f) / 0.5f;
            }
        }
    }

    AndroidBitmap_unlockPixels(env, bitmap);

    jfloatArray out = env->NewFloatArray(static_cast<jsize>(chw.size()));
    if (out != nullptr) {
        env->SetFloatArrayRegion(out, 0, static_cast<jsize>(chw.size()), chw.data());
    }
    return out;
}

/**
 * Decodes CHW float buffer [-1, 1] from Tiny-SD VAE Decoder directly into an Android RGBA_8888 Bitmap.
 */
JNIEXPORT jboolean JNICALL
Java_com_artix_studio_render_NativeImageBridge_nativeChwToBitmap(
    JNIEnv *env,
    jobject /* thiz */,
    jfloatArray chwBuffer,
    jobject outBitmap
) {
    AndroidBitmapInfo info;
    if (AndroidBitmap_getInfo(env, outBitmap, &info) != ANDROID_BITMAP_RESULT_SUCCESS) {
        return JNI_FALSE;
    }
    void *pixels = nullptr;
    if (AndroidBitmap_lockPixels(env, outBitmap, &pixels) != ANDROID_BITMAP_RESULT_SUCCESS) {
        return JNI_FALSE;
    }

    jfloat *data = env->GetFloatArrayElements(chwBuffer, nullptr);
    if (data == nullptr) {
        AndroidBitmap_unlockPixels(env, outBitmap);
        return JNI_FALSE;
    }

    const uint32_t w = info.width;
    const uint32_t h = info.height;
    const uint32_t planeSize = w * h;
    uint8_t *rgba = static_cast<uint8_t *>(pixels);

    for (uint32_t y = 0; y < h; ++y) {
        uint8_t *row = rgba + y * info.stride;
        for (uint32_t x = 0; x < w; ++x) {
            const uint32_t idx = y * w + x;
            const float r = (data[idx] * 0.5f + 0.5f) * 255.0f;
            const float g = (data[planeSize + idx] * 0.5f + 0.5f) * 255.0f;
            const float b = (data[planeSize * 2 + idx] * 0.5f + 0.5f) * 255.0f;
            row[x * 4 + 0] = clampByte(r);
            row[x * 4 + 1] = clampByte(g);
            row[x * 4 + 2] = clampByte(b);
            row[x * 4 + 3] = 255;
        }
    }

    env->ReleaseFloatArrayElements(chwBuffer, data, JNI_ABORT);
    AndroidBitmap_unlockPixels(env, outBitmap);
    return JNI_TRUE;
}

} // extern "C"
