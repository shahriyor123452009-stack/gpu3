#include <android/input.h>
#include <android/log.h>
#include <android/native_window.h>
#include <android_native_app_glue.h>
#include <webgpu/webgpu.h>
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <string>
#include <vector>

#define LOGI(...) __android_log_print(ANDROID_LOG_INFO,  "wgpuapp", __VA_ARGS__)
#define LOGE(...) __android_log_print(ANDROID_LOG_ERROR, "wgpuapp", __VA_ARGS__)

namespace {
constexpr uint32_t kMaxSpheres = 65536;
constexpr uint32_t kMaxHud     = 256;
constexpr int      kStacks     = 8;
constexpr int      kSlices     = 12;
constexpr float    kPi         = 3.14159265f;

struct Vec3 { float x, y, z; };
struct Mat4 { float m[16]; };
struct Vertex { float pos[3], nrm[3]; };
struct Inst  { float pr[4], col[4]; };
struct HudBox { float rect[4], col[4]; };
struct Uniforms {
    Mat4  vp;
    float eye[4];
    float lodRadius;
    float lodEnable;
    float pad[2];
};

static const uint8_t kDigits[10][7] = {
    {14,17,19,21,25,17,14},{4,12,4,4,4,4,14},{14,17,1,6,8,16,31},{30,1,1,14,1,1,30},
    {2,6,10,18,31,2,2},{31,16,30,1,1,17,14},{6,8,16,30,17,17,14},{31,1,2,4,8,8,8},
    {14,17,17,14,17,17,14},{14,17,17,15,1,2,12}
};

static const char* kSphereWGSL = R"(
struct U {
    vp        : mat4x4<f32>,
    eye       : vec4<f32>,
    lodRadius : f32,
    lodEnable : f32,
    pad       : vec2<f32>,
};
@group(0) @binding(0) var<uniform> u : U;

struct VO {
    @builtin(position) p : vec4<f32>,
    @location(0) n       : vec3<f32>,
    @location(1) c       : vec3<f32>,
    @location(2) world   : vec3<f32>,
};

@vertex fn vs_main(
    @location(0) pos : vec3<f32>,
    @location(1) nrm : vec3<f32>,
    @location(2) pr  : vec4<f32>,
    @location(3) col : vec4<f32>
) -> VO {
    var o : VO;
    let world = pr.xyz + pos * pr.w;
    o.p     = u.vp * vec4<f32>(world, 1.0);
    o.n     = nrm;
    o.c     = col.rgb;
    o.world = world;
    return o;
}

@fragment fn fs_main(i : VO) -> @location(0) vec4<f32> {
    var col = i.c;
    let N = normalize(i.n);
    let L = normalize(vec3<f32>(0.45, 0.85, 0.35));
    let d = max(dot(N, L), 0.18);
    col = col * d;

    if (u.lodEnable > 0.5) {
        let dist = length(i.world - u.eye.xyz);
        let t = clamp((dist - u.lodRadius) / (u.lodRadius * 2.0 + 0.001), 0.0, 1.0);
        if (t > 0.01) {
            let pixel = mix(1.0, 28.0, t * t);
            col = floor(col * pixel + 0.5) / pixel;
            let gray = dot(col, vec3<f32>(0.299, 0.587, 0.114));
            col = mix(col, vec3<f32>(gray), t * 0.65);
            col = col * (1.0 - t * 0.45);
        }
    }
    return vec4<f32>(col, 1.0);
})";

static const char* kHudWGSL = R"(
struct VO {
    @builtin(position) p : vec4<f32>,
    @location(0) c       : vec4<f32>,
};
@vertex fn vs_hud(
    @builtin(vertex_index) vid : u32,
    @location(0) r : vec4<f32>,
    @location(1) c : vec4<f32>
) -> VO {
    var q = vec2<f32>(r.x, r.y);
    switch (vid) {
        case 0u: { q = vec2<f32>(r.x, r.y); }
        case 1u: { q = vec2<f32>(r.z, r.y); }
        case 2u: { q = vec2<f32>(r.z, r.w); }
        case 3u: { q = vec2<f32>(r.x, r.y); }
        case 4u: { q = vec2<f32>(r.z, r.w); }
        default: { q = vec2<f32>(r.x, r.w); }
    }
    var o : VO;
    o.p = vec4<f32>(q, 0.0, 1.0);
    o.c = c;
    return o;
}
@fragment fn fs_hud(i : VO) -> @location(0) vec4<f32> { return i.c; })";

static Vec3 norm(Vec3 v) {
    float l = std::sqrt(v.x * v.x + v.y * v.y + v.z * v.z);
    return l < 1e-6f ? Vec3{0, 1, 0} : Vec3{v.x / l, v.y / l, v.z / l};
}
static Vec3 cross3(Vec3 a, Vec3 b) {
    return {a.y * b.z - a.z * b.y, a.z * b.x - a.x * b.z, a.x * b.y - a.y * b.x};
}
static float dot3(Vec3 a, Vec3 b) { return a.x * b.x + a.y * b.y + a.z * b.z; }

static Mat4 makeViewProj(Vec3 eye, Vec3 center, float aspect) {
    float f = 1.0f / std::tan(25.0f * kPi / 180.0f), zn = 0.2f, zf = 500.0f;
    Mat4 p{};
    p.m[0] = f / aspect; p.m[5] = f; p.m[10] = zf / (zn - zf); p.m[11] = -1.0f;
    p.m[14] = (zf * zn) / (zn - zf);
    Vec3 fwd = norm({center.x - eye.x, center.y - eye.y, center.z - eye.z});
    Vec3 s   = norm(cross3(fwd, {0, 1, 0}));
    Vec3 u   = cross3(s, fwd);
    Mat4 v{};
    v.m[0] = s.x;   v.m[4] = s.y;   v.m[8]  = s.z;   v.m[12] = -dot3(s, eye);
    v.m[1] = u.x;   v.m[5] = u.y;   v.m[9]  = u.z;   v.m[13] = -dot3(u, eye);
    v.m[2] = -fwd.x; v.m[6] = -fwd.y; v.m[10] = -fwd.z; v.m[14] =  dot3(fwd, eye);
    v.m[15] = 1.0f;
    Mat4 r{};
    for (int c = 0; c < 4; ++c)
        for (int row = 0; row < 4; ++row)
            for (int k = 0; k < 4; ++k)
                r.m[c * 4 + row] += p.m[k * 4 + row] * v.m[c * 4 + k];
    return r;
}

struct App {
    WGPUInstance       inst      = nullptr;
    WGPUSurface        surf      = nullptr;
    WGPUAdapter        adapter   = nullptr;
    WGPUDevice         dev       = nullptr;
    WGPUQueue          q         = nullptr;
    WGPUTextureFormat  fmt       = WGPUTextureFormat_RGBA8Unorm;
    WGPUTexture        depthTex  = nullptr;
    WGPUTextureView    depthView = nullptr;
    WGPURenderPipeline spPipe    = nullptr;
    WGPURenderPipeline hudPipe   = nullptr;
    WGPUBindGroup      bg        = nullptr;
    WGPUBuffer         uBuf = nullptr, vBuf = nullptr, iBuf = nullptr;
    WGPUBuffer         instBuf = nullptr, hudBuf = nullptr;
    uint32_t           idxCount  = 0;
    uint32_t           w = 1, h = 1;
    bool               ready     = false;

    int32_t ptrId = -1;
    float   baseX = 0, baseY = 0, jx = 0, jy = 0;

    Vec3 head{0, 0.55f, 0}, last{0, 0.55f, 0};
    std::vector<Inst>   spheres;
    std::vector<HudBox> hud;

    float lodRadius   = 25.0f;
    bool  lodEnabled  = true;
    bool  draggingSlider = false;
};

static WGPUShaderModule shader(WGPUDevice d, const char* code) {
    WGPUShaderSourceWGSL w{};
    w.chain.sType = WGPUSType_ShaderSourceWGSL;
    w.code = {code, WGPU_STRLEN};
    WGPUShaderModuleDescriptor m{};
    m.nextInChain = &w.chain;
    return wgpuDeviceCreateShaderModule(d, &m);
}

static void rainbow(uint32_t i, float o[4]) {
    float h = std::fmod(i * 0.017f, 6.0f);
    float x = 1.0f - std::fabs(std::fmod(h, 2.0f) - 1.0f);
    float r = 0, g = 0, b = 0;
    if      (h < 1) { r = 1; g = x; }
    else if (h < 2) { r = x; g = 1; }
    else if (h < 3) { g = 1; b = x; }
    else if (h < 4) { g = x; b = 1; }
    else if (h < 5) { r = x; b = 1; }
    else            { r = 1; b = x; }
    o[0] = r; o[1] = g; o[2] = b; o[3] = 1.0f;
}

static void resetAll(App& a) {
    a.head = a.last = {0, 0.55f, 0};
    a.spheres.assign(1, {{0, 0.55f, 0, 0.65f}, {1.0f, 0.92f, 0.25f, 1.0f}});
    if (a.q && a.instBuf)
        wgpuQueueWriteBuffer(a.q, a.instBuf, 0, a.spheres.data(), sizeof(Inst));
}

static void waitAdapter(App& a) {
    for (int i = 0; i < 20000 && !a.adapter; ++i) {
        if (a.inst) wgpuInstanceProcessEvents(a.inst);
        // ~0.05ms busy yield
        for (volatile int k = 0; k < 800; ++k) {}
    }
    LOGI("waitAdapter done, adapter=%p", (void*)a.adapter);
}
static void waitDevice(App& a) {
    for (int i = 0; i < 20000 && !a.dev; ++i) {
        if (a.inst) wgpuInstanceProcessEvents(a.inst);
        for (volatile int k = 0; k < 800; ++k) {}
    }
    LOGI("waitDevice done, device=%p", (void*)a.dev);
}

static void initGfx(App& a, ANativeWindow* win) {
    a.w = std::max(1, ANativeWindow_getWidth(win));
    a.h = std::max(1, ANativeWindow_getHeight(win));
    a.baseX = a.w * 0.22f;
    a.baseY = a.h * 0.80f;

    if (!a.inst) {
        WGPUInstanceDescriptor id{};
        a.inst = wgpuCreateInstance(&id);
        if (!a.inst) { LOGE("wgpuCreateInstance failed"); return; }
    }

    if (a.surf) { wgpuSurfaceRelease(a.surf); a.surf = nullptr; }
    WGPUSurfaceSourceAndroidNativeWindow src{};
    src.chain.sType = WGPUSType_SurfaceSourceAndroidNativeWindow;
    src.window = win;
    WGPUSurfaceDescriptor sd{};
    sd.nextInChain = &src.chain;
    a.surf = wgpuInstanceCreateSurface(a.inst, &sd);
    if (!a.surf) { LOGE("createSurface failed"); return; }

    if (!a.adapter) {
        WGPURequestAdapterOptions ao{};
        ao.compatibleSurface = a.surf;
        ao.powerPreference   = WGPUPowerPreference_LowPower;  // MediaTek often prefers LowPower
        WGPURequestAdapterCallbackInfo ac{};
        ac.mode      = WGPUCallbackMode_AllowProcessEvents;
        ac.userdata1 = &a;
        ac.callback  = [](WGPURequestAdapterStatus st, WGPUAdapter ad,
                          WGPUStringView msg, void* u, void*) {
            auto* app = static_cast<App*>(u);
            if (st == WGPURequestAdapterStatus_Success) {
                app->adapter = ad;
                LOGI("adapter OK");
            } else {
                LOGE("adapter failed: %.*s", (int)msg.length, msg.data);
            }
        };
        wgpuInstanceRequestAdapter(a.inst, &ao, ac);
        waitAdapter(a);
        if (!a.adapter) {
            LOGE("LowPower failed, trying HighPerformance");
            ao.powerPreference = WGPUPowerPreference_HighPerformance;
            wgpuInstanceRequestAdapter(a.inst, &ao, ac);
            waitAdapter(a);
        }
        if (!a.adapter) { LOGE("no adapter"); return; }
    }

    if (!a.dev) {
        WGPUDeviceDescriptor dd{};
        dd.uncapturedErrorCallbackInfo.callback =
            [](WGPUDevice const*, WGPUErrorType t, WGPUStringView m, void*, void*) {
                LOGE("GPU error %d: %.*s", (int)t, (int)m.length, m.data);
            };
        dd.deviceLostCallbackInfo.mode = WGPUCallbackMode_AllowProcessEvents;
        dd.deviceLostCallbackInfo.callback =
            [](WGPUDevice const*, WGPUDeviceLostReason, WGPUStringView m, void*, void*) {
                LOGE("device lost: %.*s", (int)m.length, m.data);
            };
        WGPURequestDeviceCallbackInfo dc{};
        dc.mode      = WGPUCallbackMode_AllowProcessEvents;
        dc.userdata1 = &a;
        dc.callback  = [](WGPURequestDeviceStatus st, WGPUDevice dv,
                          WGPUStringView msg, void* u, void*) {
            auto* app = static_cast<App*>(u);
            if (st == WGPURequestDeviceStatus_Success) {
                app->dev = dv;
                LOGI("device OK");
            } else {
                LOGE("device failed: %.*s", (int)msg.length, msg.data);
            }
        };
        wgpuAdapterRequestDevice(a.adapter, &dd, dc);
        waitDevice(a);
        if (!a.dev) { LOGE("no device"); return; }
        a.q = wgpuDeviceGetQueue(a.dev);
    }

    WGPUSurfaceCapabilities caps{};
    wgpuSurfaceGetCapabilities(a.surf, a.adapter, &caps);
    if (caps.formatCount > 0 && caps.formats)
        a.fmt = caps.formats[0];

    WGPUSurfaceConfiguration cfg{};
    cfg.device      = a.dev;
    cfg.format      = a.fmt;
    cfg.usage       = WGPUTextureUsage_RenderAttachment;
    cfg.width       = a.w;
    cfg.height      = a.h;
    cfg.presentMode = WGPUPresentMode_Fifo;
    cfg.alphaMode   = WGPUCompositeAlphaMode_Auto;
    wgpuSurfaceConfigure(a.surf, &cfg);

    if (a.depthView) { wgpuTextureViewRelease(a.depthView); a.depthView = nullptr; }
    if (a.depthTex)  { wgpuTextureRelease(a.depthTex);     a.depthTex  = nullptr; }
    WGPUTextureDescriptor td{};
    td.usage         = WGPUTextureUsage_RenderAttachment;
    td.dimension     = WGPUTextureDimension_2D;
    td.size          = {a.w, a.h, 1};
    td.format        = WGPUTextureFormat_Depth32Float;
    td.mipLevelCount = 1;
    td.sampleCount   = 1;
    a.depthTex  = wgpuDeviceCreateTexture(a.dev, &td);
    a.depthView = wgpuTextureCreateView(a.depthTex, nullptr);

    if (!a.spPipe) {
        std::vector<Vertex>   vs;
        std::vector<uint32_t> ix;
        for (int i = 0; i <= kStacks; ++i) {
            float phi = i * kPi / kStacks;
            for (int j = 0; j <= kSlices; ++j) {
                float th = j * 2.0f * kPi / kSlices;
                float x = std::sin(phi) * std::cos(th);
                float y = std::cos(phi);
                float z = std::sin(phi) * std::sin(th);
                vs.push_back({{x, y, z}, {x, y, z}});
            }
        }
        for (int i = 0; i < kStacks; ++i)
            for (int j = 0; j < kSlices; ++j) {
                uint32_t a0 = i * (kSlices + 1) + j;
                uint32_t b0 = a0 + kSlices + 1;
                ix.push_back(a0); ix.push_back(b0); ix.push_back(a0 + 1);
                ix.push_back(b0); ix.push_back(b0 + 1); ix.push_back(a0 + 1);
            }
        a.idxCount = (uint32_t)ix.size();

        auto makeBuf = [&](const void* data, size_t size, WGPUBufferUsage usage) {
            WGPUBufferDescriptor bd{};
            bd.size  = size;
            bd.usage = usage | WGPUBufferUsage_CopyDst;
            WGPUBuffer b = wgpuDeviceCreateBuffer(a.dev, &bd);
            if (data) wgpuQueueWriteBuffer(a.q, b, 0, data, size);
            return b;
        };
        a.vBuf    = makeBuf(vs.data(),  vs.size()  * sizeof(Vertex),   WGPUBufferUsage_Vertex);
        a.iBuf    = makeBuf(ix.data(),  ix.size()  * sizeof(uint32_t), WGPUBufferUsage_Index);
        a.instBuf = makeBuf(nullptr,    kMaxSpheres * sizeof(Inst),    WGPUBufferUsage_Vertex);
        a.hudBuf  = makeBuf(nullptr,    kMaxHud     * sizeof(HudBox),  WGPUBufferUsage_Vertex);

        WGPUBufferDescriptor ubd{};
        ubd.size  = sizeof(Uniforms);
        ubd.usage = WGPUBufferUsage_Uniform | WGPUBufferUsage_CopyDst;
        a.uBuf = wgpuDeviceCreateBuffer(a.dev, &ubd);

        WGPUBindGroupLayoutEntry ble{};
        ble.binding = 0;
        ble.visibility = WGPUShaderStage_Vertex | WGPUShaderStage_Fragment;
        ble.buffer.type = WGPUBufferBindingType_Uniform;
        ble.buffer.minBindingSize = sizeof(Uniforms);
        WGPUBindGroupLayoutDescriptor bgld{};
        bgld.entryCount = 1;
        bgld.entries    = &ble;
        WGPUBindGroupLayout bgl = wgpuDeviceCreateBindGroupLayout(a.dev, &bgld);

        WGPUBindGroupEntry bge{};
        bge.binding = 0;
        bge.buffer  = a.uBuf;
        bge.size    = sizeof(Uniforms);
        WGPUBindGroupDescriptor bgd{};
        bgd.layout     = bgl;
        bgd.entryCount = 1;
        bgd.entries    = &bge;
        a.bg = wgpuDeviceCreateBindGroup(a.dev, &bgd);

        WGPUPipelineLayoutDescriptor pld{};
        pld.bindGroupLayoutCount = 1;
        pld.bindGroupLayouts     = &bgl;
        WGPUPipelineLayout pl = wgpuDeviceCreatePipelineLayout(a.dev, &pld);

        WGPUShaderModule sm = shader(a.dev, kSphereWGSL);
        WGPUVertexAttribute va[2]{}, ia[2]{};
        va[0].format = WGPUVertexFormat_Float32x3; va[0].shaderLocation = 0;
        va[1].format = WGPUVertexFormat_Float32x3; va[1].offset = 12; va[1].shaderLocation = 1;
        ia[0].format = WGPUVertexFormat_Float32x4; ia[0].shaderLocation = 2;
        ia[1].format = WGPUVertexFormat_Float32x4; ia[1].offset = 16; ia[1].shaderLocation = 3;
        WGPUVertexBufferLayout vbl[2]{};
        vbl[0].stepMode = WGPUVertexStepMode_Vertex;   vbl[0].arrayStride = sizeof(Vertex); vbl[0].attributeCount = 2; vbl[0].attributes = va;
        vbl[1].stepMode = WGPUVertexStepMode_Instance; vbl[1].arrayStride = sizeof(Inst);   vbl[1].attributeCount = 2; vbl[1].attributes = ia;

        WGPUColorTargetState ct{};
        ct.format    = a.fmt;
        ct.writeMask = WGPUColorWriteMask_All;
        WGPUFragmentState fs{};
        fs.module      = sm;
        fs.entryPoint  = {"fs_main", WGPU_STRLEN};
        fs.targetCount = 1;
        fs.targets     = &ct;

        WGPUDepthStencilState ds{};
        ds.format            = WGPUTextureFormat_Depth32Float;
        ds.depthWriteEnabled = WGPUOptionalBool_True;
        ds.depthCompare      = WGPUCompareFunction_Less;
        ds.stencilFront = {WGPUCompareFunction_Always, WGPUStencilOperation_Keep,
                           WGPUStencilOperation_Keep, WGPUStencilOperation_Keep};
        ds.stencilBack  = ds.stencilFront;
        ds.stencilReadMask = ds.stencilWriteMask = 0xFFFFFFFFu;

        WGPURenderPipelineDescriptor sp{};
        sp.layout = pl;
        sp.vertex = {nullptr, sm, {"vs_main", WGPU_STRLEN}, 0, nullptr, 2, vbl};
        sp.primitive.topology  = WGPUPrimitiveTopology_TriangleList;
        sp.primitive.frontFace = WGPUFrontFace_CCW;
        sp.depthStencil = &ds;
        sp.multisample  = {nullptr, 1, 0xFFFFFFFFu, false};
        sp.fragment     = &fs;
        a.spPipe = wgpuDeviceCreateRenderPipeline(a.dev, &sp);

        WGPUShaderModule hm = shader(a.dev, kHudWGSL);
        WGPUVertexAttribute ha[2]{};
        ha[0].format = WGPUVertexFormat_Float32x4; ha[0].shaderLocation = 0;
        ha[1].format = WGPUVertexFormat_Float32x4; ha[1].offset = 16; ha[1].shaderLocation = 1;
        WGPUVertexBufferLayout hbl{};
        hbl.stepMode = WGPUVertexStepMode_Instance;
        hbl.arrayStride = sizeof(HudBox);
        hbl.attributeCount = 2;
        hbl.attributes = ha;

        WGPUBlendState bl{
            {WGPUBlendOperation_Add, WGPUBlendFactor_SrcAlpha, WGPUBlendFactor_OneMinusSrcAlpha},
            {WGPUBlendOperation_Add, WGPUBlendFactor_One,      WGPUBlendFactor_OneMinusSrcAlpha}
        };
        WGPUColorTargetState hct{};
        hct.format = a.fmt; hct.blend = &bl; hct.writeMask = WGPUColorWriteMask_All;
        WGPUFragmentState hfs{};
        hfs.module = hm; hfs.entryPoint = {"fs_hud", WGPU_STRLEN};
        hfs.targetCount = 1; hfs.targets = &hct;

        WGPUPipelineLayoutDescriptor hpld{};
        WGPURenderPipelineDescriptor hp{};
        hp.layout = wgpuDeviceCreatePipelineLayout(a.dev, &hpld);
        hp.vertex = {nullptr, hm, {"vs_hud", WGPU_STRLEN}, 0, nullptr, 1, &hbl};
        hp.primitive.topology  = WGPUPrimitiveTopology_TriangleList;
        hp.primitive.frontFace = WGPUFrontFace_CCW;
        hp.multisample = {nullptr, 1, 0xFFFFFFFFu, false};
        hp.fragment    = &hfs;
        a.hudPipe = wgpuDeviceCreateRenderPipeline(a.dev, &hp);

        a.spheres.reserve(kMaxSpheres);
        resetAll(a);
        LOGI("pipelines ready, max spheres = %u", kMaxSpheres);
    }

    a.ready = true;
    LOGI("initGfx OK %ux%u", a.w, a.h);
}

static void box(App& a, float x, float y, float bw, float bh,
                float r, float g, float b, float al) {
    if (a.hud.size() >= kMaxHud) return;
    a.hud.push_back({
        {(x / a.w) * 2 - 1, 1 - ((y + bh) / a.h) * 2,
         ((x + bw) / a.w) * 2 - 1, 1 - (y / a.h) * 2},
        {r, g, b, al}
    });
}

static void drawNumber(App& a, float x, float y, float s, const std::string& txt,
                       float r, float g, float b) {
    for (size_t k = 0; k < txt.size(); ++k) {
        char ch = txt[k];
        if (ch < '0' || ch > '9') continue;
        for (int row = 0; row < 7; ++row)
            for (int col = 0; col < 5; ++col)
                if ((kDigits[ch - '0'][row] >> (4 - col)) & 1)
                    box(a, x + k * s * 6.5f + col * s, y + row * s, s * 0.95f, s * 0.95f, r, g, b, 1.0f);
    }
}

static void frame(App& a) {
    if (!a.ready || !a.surf || a.spheres.empty()) return;

    if (a.jx * a.jx + a.jy * a.jy > 0.0025f) {
        a.head.x += a.jx * 0.28f;
        a.head.z += a.jy * 0.28f;
        a.spheres[0].pr[0] = a.head.x;
        a.spheres[0].pr[2] = a.head.z;
        wgpuQueueWriteBuffer(a.q, a.instBuf, 0, &a.spheres[0], sizeof(Inst));

        float dx = a.head.x - a.last.x;
        float dz = a.head.z - a.last.z;
        float d  = std::sqrt(dx * dx + dz * dz);
        while (d >= 0.38f && a.spheres.size() < kMaxSpheres) {
            a.last.x += dx * (0.38f / d);
            a.last.z += dz * (0.38f / d);
            Inst in{{a.last.x, 0.45f, a.last.z, 0.45f}, {}};
            uint32_t id = (uint32_t)a.spheres.size();
            rainbow(id, in.col);
            a.spheres.push_back(in);
            wgpuQueueWriteBuffer(a.q, a.instBuf, uint64_t(id) * sizeof(Inst), &in, sizeof(Inst));
            dx = a.head.x - a.last.x;
            dz = a.head.z - a.last.z;
            d  = std::sqrt(dx * dx + dz * dz);
        }
    }

    Vec3 eye{a.head.x, 19.0f, a.head.z + 17.0f};
    Uniforms u{};
    u.vp = makeViewProj(eye, a.head, float(a.w) / float(a.h));
    u.eye[0] = eye.x; u.eye[1] = eye.y; u.eye[2] = eye.z;
    u.lodRadius = a.lodRadius;
    u.lodEnable = a.lodEnabled ? 1.0f : 0.0f;
    wgpuQueueWriteBuffer(a.q, a.uBuf, 0, &u, sizeof(u));

    a.hud.clear();
    float s = std::max(5.0f, std::min(a.w, a.h) * 0.009f);

    // count
    std::string cnt = std::to_string(a.spheres.size());
    box(a, s * 2, s * 6, cnt.size() * s * 6.5f + s * 4, s * 10, 0.03f, 0.05f, 0.12f, 0.82f);
    drawNumber(a, s * 4, s * 7.5f, s, cnt, 0.35f, 0.98f, 0.72f);

    // reset button
    float rbx = a.w * 0.78f, rby = s * 4, rbw = a.w * 0.18f, rbh = s * 11;
    box(a, rbx, rby, rbw, rbh, 0.85f, 0.25f, 0.2f, 0.9f);
    box(a, rbx + rbw * 0.3f, rby + rbh * 0.25f, rbw * 0.15f, rbh * 0.5f, 1, 1, 1, 1);
    box(a, rbx + rbw * 0.3f, rby + rbh * 0.25f, rbw * 0.4f, rbh * 0.12f, 1, 1, 1, 1);
    box(a, rbx + rbw * 0.3f, rby + rbh * 0.45f, rbw * 0.35f, rbh * 0.12f, 1, 1, 1, 1);

    // joystick
    float pr = std::min(a.w, a.h) * 0.14f, kr = pr * 0.36f;
    box(a, a.baseX - pr, a.baseY - pr, pr * 2, pr * 2, 1, 1, 1, 0.18f);
    box(a, a.baseX + a.jx * pr * 0.72f - kr,
           a.baseY + a.jy * pr * 0.72f - kr, kr * 2, kr * 2, 0.25f, 0.85f, 1.0f, 0.88f);

    // LOD slider (right vertical)
    float slx = a.w * 0.88f;
    float sly = a.h * 0.22f;
    float slh = a.h * 0.45f;
    float slw = a.w * 0.055f;
    box(a, slx, sly, slw, slh, 0.12f, 0.14f, 0.2f, 0.85f);
    float t = std::clamp((a.lodRadius - 5.0f) / 115.0f, 0.0f, 1.0f);
    float fillH = slh * t;
    box(a, slx, sly + slh - fillH, slw, fillH, 0.2f, 0.7f, 1.0f, 0.95f);
    float knobY = sly + slh - fillH - s * 2.5f;
    box(a, slx - s * 1.5f, knobY, slw + s * 3, s * 5, 0.9f, 0.95f, 1.0f, 1.0f);

    std::string radTxt = std::to_string((int)a.lodRadius);
    drawNumber(a, slx - s * 18, sly + slh * 0.4f, s * 0.7f, radTxt, 0.7f, 0.9f, 1.0f);

    // toggle (green = ON, red = OFF)
    float tox = slx - s * 2, toy = sly + slh + s * 6, tow = slw + s * 4, toh = s * 10;
    if (a.lodEnabled)
        box(a, tox, toy, tow, toh, 0.15f, 0.75f, 0.35f, 0.95f);
    else
        box(a, tox, toy, tow, toh, 0.55f, 0.2f, 0.2f, 0.95f);
    box(a, tox + tow * 0.2f, toy + toh * 0.35f, tow * 0.6f, toh * 0.3f, 1, 1, 1, 0.9f);

    if (!a.hud.empty())
        wgpuQueueWriteBuffer(a.q, a.hudBuf, 0, a.hud.data(), a.hud.size() * sizeof(HudBox));

    WGPUSurfaceTexture st{};
    wgpuSurfaceGetCurrentTexture(a.surf, &st);
    if (st.status != WGPUSurfaceGetCurrentTextureStatus_SuccessOptimal &&
        st.status != WGPUSurfaceGetCurrentTextureStatus_SuccessSuboptimal) {
        if (st.texture) wgpuTextureRelease(st.texture);
        return;
    }
    WGPUTextureView tv = wgpuTextureCreateView(st.texture, nullptr);

    WGPUCommandEncoderDescriptor ced{};
    WGPUCommandEncoder enc = wgpuDeviceCreateCommandEncoder(a.dev, &ced);

    WGPURenderPassColorAttachment ca{};
    ca.view       = tv;
    ca.loadOp     = WGPULoadOp_Clear;
    ca.storeOp    = WGPUStoreOp_Store;
    ca.clearValue = {0.04, 0.05, 0.09, 1.0};
    WGPURenderPassDepthStencilAttachment dsa{};
    dsa.view            = a.depthView;
    dsa.depthLoadOp     = WGPULoadOp_Clear;
    dsa.depthStoreOp    = WGPUStoreOp_Store;
    dsa.depthClearValue = 1.0f;
    dsa.depthReadOnly   = false;
    WGPURenderPassDescriptor rpd{};
    rpd.colorAttachmentCount   = 1;
    rpd.colorAttachments       = &ca;
    rpd.depthStencilAttachment = &dsa;

    WGPURenderPassEncoder rp = wgpuCommandEncoderBeginRenderPass(enc, &rpd);

    wgpuRenderPassEncoderSetPipeline(rp, a.spPipe);
    wgpuRenderPassEncoderSetBindGroup(rp, 0, a.bg, 0, nullptr);
    wgpuRenderPassEncoderSetVertexBuffer(rp, 0, a.vBuf, 0, WGPU_WHOLE_SIZE);
    wgpuRenderPassEncoderSetVertexBuffer(rp, 1, a.instBuf, 0, a.spheres.size() * sizeof(Inst));
    wgpuRenderPassEncoderSetIndexBuffer(rp, a.iBuf, WGPUIndexFormat_Uint32, 0, WGPU_WHOLE_SIZE);
    wgpuRenderPassEncoderDrawIndexed(rp, a.idxCount, (uint32_t)a.spheres.size(), 0, 0, 0);

    if (!a.hud.empty()) {
        wgpuRenderPassEncoderSetPipeline(rp, a.hudPipe);
        wgpuRenderPassEncoderSetVertexBuffer(rp, 0, a.hudBuf, 0, a.hud.size() * sizeof(HudBox));
        wgpuRenderPassEncoderDraw(rp, 6, (uint32_t)a.hud.size(), 0, 0);
    }

    wgpuRenderPassEncoderEnd(rp);
    WGPUCommandBufferDescriptor cbd{};
    WGPUCommandBuffer cmd = wgpuCommandEncoderFinish(enc, &cbd);
    wgpuQueueSubmit(a.q, 1, &cmd);
    wgpuSurfacePresent(a.surf);

    wgpuCommandBufferRelease(cmd);
    wgpuCommandEncoderRelease(enc);
    wgpuRenderPassEncoderRelease(rp);
    wgpuTextureViewRelease(tv);
    wgpuTextureRelease(st.texture);
}

static bool hit(float x, float y, float bx, float by, float bw, float bh) {
    return x >= bx && x <= bx + bw && y >= by && y <= by + bh;
}

static int32_t onInput(android_app* app, AInputEvent* ev) {
    auto* a = static_cast<App*>(app->userData);
    if (!a || AInputEvent_getType(ev) != AINPUT_EVENT_TYPE_MOTION) return 0;

    int32_t act = AMotionEvent_getAction(ev);
    int32_t m   = act & AMOTION_EVENT_ACTION_MASK;
    int32_t pi  = (act & AMOTION_EVENT_ACTION_POINTER_INDEX_MASK) >> AMOTION_EVENT_ACTION_POINTER_INDEX_SHIFT;
    float   mx  = AMotionEvent_getX(ev, pi);
    float   my  = AMotionEvent_getY(ev, pi);

    float s   = std::max(5.0f, std::min(a->w, a->h) * 0.009f);
    float slx = a->w * 0.88f, sly = a->h * 0.22f, slh = a->h * 0.45f, slw = a->w * 0.055f;
    float tox = slx - s * 2, toy = sly + slh + s * 6, tow = slw + s * 4, toh = s * 10;
    float rbx = a->w * 0.78f, rby = s * 4, rbw = a->w * 0.18f, rbh = s * 11;

    if (m == AMOTION_EVENT_ACTION_DOWN || m == AMOTION_EVENT_ACTION_POINTER_DOWN) {
        if (hit(mx, my, rbx, rby, rbw, rbh) && a->ready) {
            resetAll(*a);
            return 1;
        }
        if (hit(mx, my, tox, toy, tow, toh)) {
            a->lodEnabled = !a->lodEnabled;
            return 1;
        }
        if (hit(mx, my, slx - s * 4, sly - s * 4, slw + s * 8, slh + s * 8)) {
            a->draggingSlider = true;
            float tt = 1.0f - (my - sly) / slh;
            tt = std::clamp(tt, 0.0f, 1.0f);
            a->lodRadius = 5.0f + tt * 115.0f;
            return 1;
        }
        if (a->ptrId == -1) {
            a->ptrId = AMotionEvent_getPointerId(ev, pi);
            a->baseX = mx; a->baseY = my;
            a->jx = a->jy = 0;
        }
        return 1;
    }

    if (m == AMOTION_EVENT_ACTION_MOVE) {
        if (a->draggingSlider) {
            float tt = 1.0f - (my - sly) / slh;
            tt = std::clamp(tt, 0.0f, 1.0f);
            a->lodRadius = 5.0f + tt * 115.0f;
            return 1;
        }
        for (size_t i = 0; i < AMotionEvent_getPointerCount(ev); ++i) {
            if (AMotionEvent_getPointerId(ev, i) == a->ptrId) {
                float mr = std::max(40.0f, std::min(a->w, a->h) * 0.14f);
                float dx = (AMotionEvent_getX(ev, i) - a->baseX) / mr;
                float dy = (AMotionEvent_getY(ev, i) - a->baseY) / mr;
                float l  = std::sqrt(dx * dx + dy * dy);
                if (l > 1.0f) { dx /= l; dy /= l; }
                a->jx = dx; a->jy = dy;
                break;
            }
        }
        return 1;
    }

    if (m == AMOTION_EVENT_ACTION_UP || m == AMOTION_EVENT_ACTION_POINTER_UP ||
        m == AMOTION_EVENT_ACTION_CANCEL) {
        a->draggingSlider = false;
        if (AMotionEvent_getPointerId(ev, pi) == a->ptrId || m == AMOTION_EVENT_ACTION_CANCEL) {
            a->ptrId = -1;
            a->jx = a->jy = 0;
            a->baseX = a->w * 0.22f;
            a->baseY = a->h * 0.80f;
        }
        return 1;
    }
    return 0;
}

static void onCmd(android_app* app, int32_t cmd) {
    auto* a = static_cast<App*>(app->userData);
    if (cmd == APP_CMD_INIT_WINDOW && app->window) {
        initGfx(*a, app->window);
    } else if (cmd == APP_CMD_TERM_WINDOW) {
        a->ready = false;
        if (a->surf) {
            wgpuSurfaceRelease(a->surf);
            a->surf = nullptr;
        }
    } else if (cmd == APP_CMD_WINDOW_RESIZED && app->window && a->ready) {
        initGfx(*a, app->window);
    }
}
} // namespace

void android_main(android_app* app) {
    App a{};
    app->userData     = &a;
    app->onAppCmd     = onCmd;
    app->onInputEvent = onInput;

    LOGI("========== wgpuapp BUILD 2026-12-31-v3 ==========");
    LOGI("android_main start");
    while (true) {
        int ev = 0;
        android_poll_source* src = nullptr;
        while (ALooper_pollOnce(a.ready ? 0 : -1, nullptr, &ev, reinterpret_cast<void**>(&src)) >= 0) {
            if (src) src->process(app, src);
            if (app->destroyRequested) return;
        }
        if (a.ready) frame(a);
    }
}
