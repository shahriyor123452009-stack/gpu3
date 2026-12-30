// Android qismi: oyna, sensor va GPU (Vulkan) ni ishga tushirish.
#include <android/input.h>
#include <android/log.h>
#include <android/native_window.h>
#include <android_native_app_glue.h>
#include <webgpu/wgpu.h>
#include <time.h>
#include "renderer.h"

#define LOGI(...) __android_log_print(ANDROID_LOG_INFO,  "wgpuapp", __VA_ARGS__)
#define LOGE(...) __android_log_print(ANDROID_LOG_ERROR, "wgpuapp", __VA_ARGS__)

namespace {
struct App {
    WGPUInstance inst = nullptr;
    WGPUSurface  surf = nullptr;
    WGPUAdapter  adapter = nullptr;
    WGPUDevice   dev = nullptr;
    WGPUSurfaceConfiguration cfg{};
    Scene scene;
    bool sceneReady = false, ready = false;
};

static void onError(WGPUDevice const*, WGPUErrorType t, WGPUStringView m, void*, void*) {
    LOGE("GPU xato %d: %.*s", (int)t, (int)m.length, m.data);
}

// wgpu-native bu so'rovlarga javobni ProcessEvents ichida qaytaradi
static bool requestDevice(App& a) {
    WGPURequestAdapterOptions ao{};
    ao.compatibleSurface = a.surf;
    ao.powerPreference = WGPUPowerPreference_HighPerformance;
    WGPURequestAdapterCallbackInfo ac{};
    ac.mode = WGPUCallbackMode_AllowProcessEvents;
    ac.userdata1 = &a;
    ac.callback = [](WGPURequestAdapterStatus st, WGPUAdapter ad, WGPUStringView m, void* u, void*) {
        if (st == WGPURequestAdapterStatus_Success) static_cast<App*>(u)->adapter = ad;
        else LOGE("adapter: %.*s", (int)m.length, m.data);
    };
    if (!a.adapter) wgpuInstanceRequestAdapter(a.inst, &ao, ac);
    for (int i = 0; i < 2000 && !a.adapter; ++i) wgpuInstanceProcessEvents(a.inst);
    if (!a.adapter) return false;

    WGPUDeviceDescriptor dd{};
    dd.uncapturedErrorCallbackInfo.callback = onError;
    WGPURequestDeviceCallbackInfo dc{};
    dc.mode = WGPUCallbackMode_AllowProcessEvents;
    dc.userdata1 = &a;
    dc.callback = [](WGPURequestDeviceStatus st, WGPUDevice d, WGPUStringView m, void* u, void*) {
        if (st == WGPURequestDeviceStatus_Success) static_cast<App*>(u)->dev = d;
        else LOGE("device: %.*s", (int)m.length, m.data);
    };
    wgpuAdapterRequestDevice(a.adapter, &dd, dc);
    for (int i = 0; i < 2000 && !a.dev; ++i) wgpuInstanceProcessEvents(a.inst);
    return a.dev != nullptr;
}

static void initWindow(App& a, ANativeWindow* win) {
    if (!a.inst) {
        WGPUInstanceExtras ex{};
        ex.chain.sType = (WGPUSType)WGPUSType_InstanceExtras;
        ex.backends = WGPUInstanceBackend_Vulkan;   // to'g'ridan-to'g'ri Vulkan orqali GPU
        WGPUInstanceDescriptor id{};
        id.nextInChain = &ex.chain;
        a.inst = wgpuCreateInstance(&id);
        if (!a.inst) { LOGE("instance yaratilmadi"); return; }
    }
    WGPUSurfaceSourceAndroidNativeWindow src{};
    src.chain.sType = WGPUSType_SurfaceSourceAndroidNativeWindow;
    src.window = win;
    WGPUSurfaceDescriptor sd{};
    sd.nextInChain = &src.chain;
    a.surf = wgpuInstanceCreateSurface(a.inst, &sd);
    if (!a.surf) { LOGE("surface yaratilmadi"); return; }
    if (!a.dev && !requestDevice(a)) return;

    WGPUSurfaceCapabilities caps{};
    wgpuSurfaceGetCapabilities(a.surf, a.adapter, &caps);
    if (!caps.formatCount) { LOGE("surface formati yo'q"); return; }
    WGPUTextureFormat fmt = a.sceneReady ? a.scene.fmt : caps.formats[0];
    wgpuSurfaceCapabilitiesFreeMembers(caps);

    a.cfg = {};
    a.cfg.device = a.dev;
    a.cfg.format = fmt;
    a.cfg.usage = WGPUTextureUsage_RenderAttachment;
    a.cfg.width = std::max(1, ANativeWindow_getWidth(win));
    a.cfg.height = std::max(1, ANativeWindow_getHeight(win));
    a.cfg.presentMode = WGPUPresentMode_Fifo;
    a.cfg.alphaMode = WGPUCompositeAlphaMode_Auto;
    wgpuSurfaceConfigure(a.surf, &a.cfg);

    if (!a.sceneReady) { a.scene.init(a.dev, fmt); a.sceneReady = true; }
    a.scene.resize(a.cfg.width, a.cfg.height);
    a.ready = true;
    LOGI("tayyor %ux%u", a.cfg.width, a.cfg.height);
}

static void frame(App& a) {
    WGPUSurfaceTexture st{};
    wgpuSurfaceGetCurrentTexture(a.surf, &st);
    if (st.status != WGPUSurfaceGetCurrentTextureStatus_SuccessOptimal &&
        st.status != WGPUSurfaceGetCurrentTextureStatus_SuccessSuboptimal) {
        if (st.texture) wgpuTextureRelease(st.texture);
        wgpuSurfaceConfigure(a.surf, &a.cfg);
        return;
    }
    WGPUTextureView view = wgpuTextureCreateView(st.texture, nullptr);
    a.scene.render(view);
    wgpuSurfacePresent(a.surf);
    wgpuTextureViewRelease(view);
    wgpuTextureRelease(st.texture);
}

static int32_t onInput(android_app* app, AInputEvent* ev) {
    App& a = *static_cast<App*>(app->userData);
    if (AInputEvent_getType(ev) != AINPUT_EVENT_TYPE_MOTION || !a.ready) return 0;
    int32_t act = AMotionEvent_getAction(ev);
    int32_t m = act & AMOTION_EVENT_ACTION_MASK;
    size_t i = (act & AMOTION_EVENT_ACTION_POINTER_INDEX_MASK) >> AMOTION_EVENT_ACTION_POINTER_INDEX_SHIFT;
    switch (m) {
        case AMOTION_EVENT_ACTION_DOWN:
        case AMOTION_EVENT_ACTION_POINTER_DOWN:
            a.scene.touchDown(AMotionEvent_getPointerId(ev, i), AMotionEvent_getX(ev, i), AMotionEvent_getY(ev, i));
            break;
        case AMOTION_EVENT_ACTION_MOVE:
            for (size_t k = 0; k < AMotionEvent_getPointerCount(ev); ++k)
                a.scene.touchMove(AMotionEvent_getPointerId(ev, k), AMotionEvent_getX(ev, k), AMotionEvent_getY(ev, k));
            break;
        case AMOTION_EVENT_ACTION_UP:
        case AMOTION_EVENT_ACTION_POINTER_UP:
            a.scene.touchUp(AMotionEvent_getPointerId(ev, i));
            break;
        case AMOTION_EVENT_ACTION_CANCEL:
            a.scene.touchCancel();
            break;
    }
    return 1;
}

static void onCmd(android_app* app, int32_t cmd) {
    App& a = *static_cast<App*>(app->userData);
    if (cmd == APP_CMD_INIT_WINDOW && app->window) {
        initWindow(a, app->window);
    } else if (cmd == APP_CMD_TERM_WINDOW) {
        a.ready = false;
        a.scene.touchCancel();
        if (a.surf) { wgpuSurfaceRelease(a.surf); a.surf = nullptr; }
    }
}

static double now() {
    timespec t{};
    clock_gettime(CLOCK_MONOTONIC, &t);
    return t.tv_sec + t.tv_nsec * 1e-9;
}
} // namespace

void android_main(android_app* app) {
    // Activity qayta yaratilganda android_main yana chaqiriladi
    cloneCount = 0;
    App a{};
    app->userData = &a;
    app->onAppCmd = onCmd;
    app->onInputEvent = onInput;
    double prev = now();
    while (true) {
        int events = 0;
        android_poll_source* source = nullptr;
        while (ALooper_pollOnce(a.ready ? 0 : -1, nullptr, &events, reinterpret_cast<void**>(&source)) >= 0) {
            if (source) source->process(app, source);
            if (app->destroyRequested) {
                if (a.surf) wgpuSurfaceRelease(a.surf);
                return;
            }
        }
        if (a.ready) {
            double t = now();
            a.scene.update((float)(t - prev));
            prev = t;
            frame(a);
        }
    }
}
