-keep class com.artix.studio.data.schema.** { *; }
-keep class com.artix.studio.data.db.** { *; }
-keep class com.artix.studio.ai.** { *; }
-keep class ai.onnxruntime.** { *; }
-keep class com.microsoft.onnxruntime.** { *; }
-keep class com.google.ai.edge.litertlm.** { *; }

-keepclasseswithmembernames class com.artix.studio.render.NativeImageBridge {
    native <methods>;
}

-keepattributes *Annotation*, InnerClasses
-keepclassmembers class **$$serializer {
    *;
}
