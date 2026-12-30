cmake_minimum_required(VERSION 3.22.1)
project(wgpuapp C CXX)

if(NOT ANDROID_ABI STREQUAL "arm64-v8a")
    message(FATAL_ERROR "Only arm64-v8a is supported: ${ANDROID_ABI}")
endif()

set(WGPU_VERSION v29.0.1.1)
set(WGPU_DIR ${CMAKE_CURRENT_BINARY_DIR}/wgpu)
if(NOT EXISTS ${WGPU_DIR}/lib/libwgpu_native.so)
    file(DOWNLOAD
        https://github.com/gfx-rs/wgpu-native/releases/download/${WGPU_VERSION}/wgpu-android-aarch64-release.zip
        ${CMAKE_CURRENT_BINARY_DIR}/wgpu.zip
        EXPECTED_HASH SHA256=721741f1b05a20c1738166bedf7a5efb2ba4b382da689526d3fc33de22bdd573
        TLS_VERIFY ON)
    file(ARCHIVE_EXTRACT INPUT ${CMAKE_CURRENT_BINARY_DIR}/wgpu.zip DESTINATION ${WGPU_DIR})
endif()

add_library(wgpu_native SHARED IMPORTED)
set_target_properties(wgpu_native PROPERTIES
    IMPORTED_LOCATION ${WGPU_DIR}/lib/libwgpu_native.so
    INTERFACE_INCLUDE_DIRECTORIES ${WGPU_DIR}/include
    IMPORTED_NO_SONAME TRUE)

set(GLUE ${ANDROID_NDK}/sources/android/native_app_glue)
add_library(app_glue STATIC ${GLUE}/android_native_app_glue.c)
target_include_directories(app_glue PUBLIC ${GLUE})

add_library(wgpuapp SHARED main.cpp)
target_compile_features(wgpuapp PRIVATE cxx_std_17)
target_link_libraries(wgpuapp PRIVATE app_glue wgpu_native android log)
# Force export of NativeActivity entry. Do NOT force 16KB page size –
# Tecno Spark 20 Pro (and most Helio devices) use 4KB pages.
target_link_options(wgpuapp PRIVATE -u ANativeActivity_onCreate)

# libwgpu_native.so APK ichiga tushishi uchun chiqish papkasiga nusxalanadi
add_custom_command(TARGET wgpuapp POST_BUILD
    COMMAND ${CMAKE_COMMAND} -E copy_if_different
        ${WGPU_DIR}/lib/libwgpu_native.so
        $<TARGET_FILE_DIR:wgpuapp>/libwgpu_native.so)
