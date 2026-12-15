package com.artix.studio.render

import android.graphics.Bitmap

object NativeImageBridge {
    init {
        System.loadLibrary("artix_native")
    }

    external fun nativeAnalyzeBitmapStats(bitmap: Bitmap): FloatArray?

    external fun nativeBitmapToNormalizedChw(bitmap: Bitmap, zeroCentered: Boolean): FloatArray?

    external fun nativeChwToBitmap(chwBuffer: FloatArray, outBitmap: Bitmap): Boolean
}
