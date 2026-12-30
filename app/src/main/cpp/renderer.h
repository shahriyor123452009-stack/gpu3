// Platformaga bog'liq bo'lmagan qism: sahna, nusxalar, GPU chizish va ekran tugmalari.
#pragma once
#include <webgpu/webgpu.h>
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <string>
#include <vector>

// Barcha qoldirilgan nusxalar soni (boshqariladigan shar hisobga kirmaydi)
static uint32_t cloneCount = 0;

constexpr uint32_t kMaxClones = 1000000;
constexpr uint32_t kMaxHud    = 4096;
constexpr uint32_t kPixel     = 8;        // uzoqdagilar 8 marta past aniqlikda chiziladi
constexpr float    kPi        = 3.14159265f;
constexpr float    kMinRadius = 3.0f, kMaxRadius = 40.0f;
constexpr float    kStep      = 0.38f;    // nusxalar orasi
constexpr float    kSpeed     = 9.0f;     // shar tezligi (birlik/soniya)

struct Vec3 { float x, y, z; };
struct Mat4 { float m[16]; };
struct Vertex { float pos[3]; };
struct Inst   { float pr[4], col[4]; };
struct HudBox { float rect[4], col[4]; };
struct Uniforms { Mat4 vp; float misc[4]; };

static const char* kSphereWGSL = R"(
struct U { vp : mat4x4<f32>, misc : vec4<f32>, };
@group(0) @binding(0) var<uniform> u : U;
struct VO {
    @builtin(position) p : vec4<f32>,
    @location(0) n : vec3<f32>,
    @location(1) c : vec3<f32>,
};
@vertex fn vs_main(@location(0) pos : vec3<f32>,
                   @location(1) pr  : vec4<f32>,
                   @location(2) col : vec4<f32>) -> VO {
    var o : VO;
    o.p = u.vp * vec4<f32>(pr.xyz + pos * pr.w, 1.0);
    o.n = pos;
    o.c = col.rgb;
    return o;
}
fn light(i : VO) -> vec3<f32> {
    let L = normalize(vec3<f32>(0.45, 0.85, 0.35));
    return i.c * max(dot(normalize(i.n), L), 0.2);
}
@fragment fn fs_near(i : VO) -> @location(0) vec4<f32> {
    return vec4<f32>(light(i), 1.0);
}
@fragment fn fs_far(i : VO) -> @location(0) vec4<f32> {
    let c = light(i);
    let gray = dot(c, vec3<f32>(0.299, 0.587, 0.114));
    let q = floor(mix(c, vec3<f32>(gray), 0.6) * 5.0 + 0.5) / 5.0;
    return vec4<f32>(q * 0.6, 1.0);
})";

// Past aniqlikdagi rasmni ekranga kattalashtirib chiqaradi (depth bilan birga)
static const char* kBlitWGSL = R"(
@group(0) @binding(0) var color : texture_2d<f32>;
@group(0) @binding(1) var depth : texture_depth_2d;
@vertex fn vs_blit(@builtin(vertex_index) i : u32) -> @builtin(position) vec4<f32> {
    let p = vec2<f32>(f32((i << 1u) & 2u), f32(i & 2u));
    return vec4<f32>(p * 2.0 - 1.0, 0.0, 1.0);
}
struct Out { @location(0) c : vec4<f32>, @builtin(frag_depth) d : f32, };
@fragment fn fs_blit(@builtin(position) p : vec4<f32>) -> Out {
    let dim = textureDimensions(color);
    let t = min(vec2<u32>(p.xy) / 8u, dim - vec2<u32>(1u, 1u));
    let d = textureLoad(depth, t, 0);
    if (d >= 1.0) { discard; }
    var o : Out;
    o.c = textureLoad(color, t, 0);
    o.d = d;
    return o;
})";

static const char* kHudWGSL = R"(
struct VO { @builtin(position) p : vec4<f32>, @location(0) c : vec4<f32>, };
@vertex fn vs_hud(@builtin(vertex_index) i : u32,
                  @location(0) r : vec4<f32>,
                  @location(1) c : vec4<f32>) -> VO {
    var xs = array<f32, 6>(r.x, r.z, r.z, r.x, r.z, r.x);
    var ys = array<f32, 6>(r.y, r.y, r.w, r.y, r.w, r.w);
    var o : VO;
    o.p = vec4<f32>(xs[i], ys[i], 0.0, 1.0);
    o.c = c;
    return o;
}
@fragment fn fs_hud(i : VO) -> @location(0) vec4<f32> { return i.c; })";

struct Glyph { char ch; uint8_t row[7]; };
static const Glyph kFont[] = {
    {'0',{14,17,19,21,25,17,14}}, {'1',{4,12,4,4,4,4,14}},   {'2',{14,17,1,6,8,16,31}},
    {'3',{30,1,1,14,1,1,30}},     {'4',{2,6,10,18,31,2,2}},  {'5',{31,16,30,1,1,17,14}},
    {'6',{6,8,16,30,17,17,14}},   {'7',{31,1,2,4,8,8,8}},    {'8',{14,17,17,14,17,17,14}},
    {'9',{14,17,17,15,1,2,12}},   {'A',{14,17,17,31,17,17,17}}, {'D',{30,17,17,17,17,17,30}},
    {'E',{31,16,16,30,16,16,31}}, {'F',{31,16,16,30,16,16,16}}, {'I',{14,4,4,4,4,4,14}},
    {'N',{17,25,21,19,17,17,17}}, {'O',{14,17,17,17,17,17,14}}, {'P',{30,17,17,30,16,16,16}},
    {'R',{30,17,17,30,20,18,17}}, {'S',{15,16,16,14,1,1,30}},   {'T',{31,4,4,4,4,4,4}},
    {'U',{17,17,17,17,17,17,14}}, {'X',{17,17,10,4,10,17,17}},  {'+',{0,4,4,31,4,4,0}},
};

struct Rect {
    float x, y, w, h;
    bool hit(float px, float py) const { return px >= x && px <= x + w && py >= y && py <= y + h; }
};

struct Scene {
    WGPUDevice dev = nullptr;
    WGPUQueue  q   = nullptr;
    WGPUTextureFormat fmt = WGPUTextureFormat_RGBA8Unorm;
    uint32_t w = 1, h = 1;

    WGPURenderPipeline nearPipe = nullptr, farPipe = nullptr, blitPipe = nullptr, hudPipe = nullptr;
    WGPUBindGroupLayout blitLayout = nullptr;
    WGPUBindGroup uBind = nullptr, blitBind = nullptr;
    WGPUBuffer uBuf = nullptr, hudBuf = nullptr, nearInst = nullptr, farInst = nullptr;
    struct Mesh { WGPUBuffer v = nullptr, i = nullptr; uint32_t count = 0; } hi, lo;
    WGPUTexture depth = nullptr, farColor = nullptr, farDepth = nullptr;
    WGPUTextureView depthView = nullptr, farColorView = nullptr, farDepthView = nullptr;

    Vec3 head{0, 0.55f, 0}, last{0, 0.55f, 0};
    std::vector<Inst> clones, nearList, farList;
    std::vector<HudBox> hud;
    bool dirty = true;

    float radius = 8.0f;
    bool  radiusOn = true;
    float jx = 0, jy = 0, joyX = 0, joyY = 0;
    int   joyId = -1, sliderId = -1;
    float fps = 0, fpsTime = 0;
    int   fpsFrames = 0;

    // ---------- ekran joylashuvi ----------
    float unit() const { return std::max(2.0f, std::min(w, h) * 0.006f); }
    Rect resetBtn()  const { return {w * 0.66f, h * 0.05f, w * 0.30f, h * 0.045f}; }
    Rect addBtn()    const { return {w * 0.66f, h * 0.11f, w * 0.30f, h * 0.045f}; }
    Rect slider()    const { return {w * 0.86f, h * 0.30f, w * 0.07f, h * 0.34f}; }
    Rect toggleBtn() const { return {w * 0.81f, h * 0.67f, w * 0.17f, h * 0.045f}; }
    float joyRadius() const { return std::min(w, h) * 0.15f; }

    // ---------- GPU resurslari ----------
    WGPUShaderModule shader(const char* code) {
        WGPUShaderSourceWGSL src{};
        src.chain.sType = WGPUSType_ShaderSourceWGSL;
        src.code = {code, WGPU_STRLEN};
        WGPUShaderModuleDescriptor d{};
        d.nextInChain = &src.chain;
        return wgpuDeviceCreateShaderModule(dev, &d);
    }

    WGPUBuffer buffer(const void* data, size_t size, WGPUBufferUsage usage) {
        WGPUBufferDescriptor d{};
        d.size  = size;
        d.usage = usage | WGPUBufferUsage_CopyDst;
        WGPUBuffer b = wgpuDeviceCreateBuffer(dev, &d);
        if (data) wgpuQueueWriteBuffer(q, b, 0, data, size);
        return b;
    }

    Mesh sphere(int stacks, int slices) {
        std::vector<Vertex> vs;
        std::vector<uint32_t> ix;
        for (int i = 0; i <= stacks; ++i)
            for (int j = 0; j <= slices; ++j) {
                float phi = i * kPi / stacks, th = j * 2 * kPi / slices;
                vs.push_back({{std::sin(phi) * std::cos(th), std::cos(phi), std::sin(phi) * std::sin(th)}});
            }
        for (int i = 0; i < stacks; ++i)
            for (int j = 0; j < slices; ++j) {
                uint32_t a = i * (slices + 1) + j, b = a + slices + 1;
                for (uint32_t k : {a, a + 1, b, b, a + 1, b + 1}) ix.push_back(k);
            }
        Mesh m;
        m.v = buffer(vs.data(), vs.size() * sizeof(Vertex), WGPUBufferUsage_Vertex);
        m.i = buffer(ix.data(), ix.size() * sizeof(uint32_t), WGPUBufferUsage_Index);
        m.count = (uint32_t)ix.size();
        return m;
    }

    // Bitta render pass ichidagi hamma pipeline bir xil depth formatiga ega bo'lishi SHART
    WGPURenderPipeline pipeline(WGPUShaderModule sm, const char* vs, const char* fs,
                                uint32_t bufCount, const WGPUVertexBufferLayout* bufs,
                                WGPUBindGroupLayout bgl, bool depthTest, bool alpha) {
        WGPUPipelineLayoutDescriptor ld{};
        ld.bindGroupLayoutCount = bgl ? 1 : 0;
        ld.bindGroupLayouts = bgl ? &bgl : nullptr;
        WGPUPipelineLayout layout = wgpuDeviceCreatePipelineLayout(dev, &ld);

        WGPUBlendState blend{
            {WGPUBlendOperation_Add, WGPUBlendFactor_SrcAlpha, WGPUBlendFactor_OneMinusSrcAlpha},
            {WGPUBlendOperation_Add, WGPUBlendFactor_One, WGPUBlendFactor_OneMinusSrcAlpha}};
        WGPUColorTargetState target{};
        target.format = fmt;
        target.blend = alpha ? &blend : nullptr;
        target.writeMask = WGPUColorWriteMask_All;
        WGPUFragmentState frag{};
        frag.module = sm;
        frag.entryPoint = {fs, WGPU_STRLEN};
        frag.targetCount = 1;
        frag.targets = &target;

        WGPUDepthStencilState ds{};
        ds.format = WGPUTextureFormat_Depth32Float;
        ds.depthWriteEnabled = depthTest ? WGPUOptionalBool_True : WGPUOptionalBool_False;
        ds.depthCompare = depthTest ? WGPUCompareFunction_Less : WGPUCompareFunction_Always;
        ds.stencilFront = {WGPUCompareFunction_Always, WGPUStencilOperation_Keep,
                           WGPUStencilOperation_Keep, WGPUStencilOperation_Keep};
        ds.stencilBack = ds.stencilFront;

        WGPURenderPipelineDescriptor d{};
        d.layout = layout;
        d.vertex.module = sm;
        d.vertex.entryPoint = {vs, WGPU_STRLEN};
        d.vertex.bufferCount = bufCount;
        d.vertex.buffers = bufs;
        d.primitive.topology = WGPUPrimitiveTopology_TriangleList;
        d.primitive.frontFace = WGPUFrontFace_CCW;
        d.depthStencil = &ds;
        d.multisample.count = 1;
        d.multisample.mask = 0xFFFFFFFFu;
        d.fragment = &frag;
        WGPURenderPipeline p = wgpuDeviceCreateRenderPipeline(dev, &d);
        wgpuPipelineLayoutRelease(layout);
        return p;
    }

    void init(WGPUDevice device, WGPUTextureFormat format) {
        dev = device;
        q = wgpuDeviceGetQueue(dev);
        fmt = format;
        hi = sphere(8, 12);
        lo = sphere(4, 6);
        uBuf     = buffer(nullptr, sizeof(Uniforms), WGPUBufferUsage_Uniform);
        hudBuf   = buffer(nullptr, kMaxHud * sizeof(HudBox), WGPUBufferUsage_Vertex);
        nearInst = buffer(nullptr, (kMaxClones + 1) * sizeof(Inst), WGPUBufferUsage_Vertex);
        farInst  = buffer(nullptr, (kMaxClones + 1) * sizeof(Inst), WGPUBufferUsage_Vertex);

        WGPUBindGroupLayoutEntry ue{};
        ue.binding = 0;
        ue.visibility = WGPUShaderStage_Vertex;
        ue.buffer.type = WGPUBufferBindingType_Uniform;
        WGPUBindGroupLayoutDescriptor ud{};
        ud.entryCount = 1;
        ud.entries = &ue;
        WGPUBindGroupLayout ubl = wgpuDeviceCreateBindGroupLayout(dev, &ud);
        WGPUBindGroupEntry be{};
        be.binding = 0;
        be.buffer = uBuf;
        be.size = sizeof(Uniforms);
        WGPUBindGroupDescriptor bd{};
        bd.layout = ubl;
        bd.entryCount = 1;
        bd.entries = &be;
        uBind = wgpuDeviceCreateBindGroup(dev, &bd);

        WGPUBindGroupLayoutEntry te[2]{};
        te[0].binding = 0;
        te[0].visibility = WGPUShaderStage_Fragment;
        te[0].texture.sampleType = WGPUTextureSampleType_UnfilterableFloat;
        te[0].texture.viewDimension = WGPUTextureViewDimension_2D;
        te[1] = te[0];
        te[1].binding = 1;
        te[1].texture.sampleType = WGPUTextureSampleType_Depth;
        WGPUBindGroupLayoutDescriptor td{};
        td.entryCount = 2;
        td.entries = te;
        blitLayout = wgpuDeviceCreateBindGroupLayout(dev, &td);

        WGPUVertexAttribute va{}, ia[2]{};
        va.format = WGPUVertexFormat_Float32x3;
        va.shaderLocation = 0;
        ia[0].format = WGPUVertexFormat_Float32x4; ia[0].shaderLocation = 1;
        ia[1].format = WGPUVertexFormat_Float32x4; ia[1].shaderLocation = 2; ia[1].offset = 16;
        WGPUVertexBufferLayout vb[2]{};
        vb[0].stepMode = WGPUVertexStepMode_Vertex;
        vb[0].arrayStride = sizeof(Vertex);
        vb[0].attributeCount = 1;
        vb[0].attributes = &va;
        vb[1].stepMode = WGPUVertexStepMode_Instance;
        vb[1].arrayStride = sizeof(Inst);
        vb[1].attributeCount = 2;
        vb[1].attributes = ia;

        WGPUShaderModule sm = shader(kSphereWGSL);
        nearPipe = pipeline(sm, "vs_main", "fs_near", 2, vb, ubl, true, false);
        farPipe  = pipeline(sm, "vs_main", "fs_far",  2, vb, ubl, true, false);
        blitPipe = pipeline(shader(kBlitWGSL), "vs_blit", "fs_blit", 0, nullptr, blitLayout, true, false);

        WGPUVertexAttribute ha[2]{};
        ha[0].format = WGPUVertexFormat_Float32x4; ha[0].shaderLocation = 0;
        ha[1].format = WGPUVertexFormat_Float32x4; ha[1].shaderLocation = 1; ha[1].offset = 16;
        WGPUVertexBufferLayout hb{};
        hb.stepMode = WGPUVertexStepMode_Instance;
        hb.arrayStride = sizeof(HudBox);
        hb.attributeCount = 2;
        hb.attributes = ha;
        hudPipe = pipeline(shader(kHudWGSL), "vs_hud", "fs_hud", 1, &hb, nullptr, false, true);
    }

    WGPUTexture texture(uint32_t tw, uint32_t th, WGPUTextureFormat f, WGPUTextureUsage usage) {
        WGPUTextureDescriptor d{};
        d.usage = usage;
        d.dimension = WGPUTextureDimension_2D;
        d.size = {tw, th, 1};
        d.format = f;
        d.mipLevelCount = 1;
        d.sampleCount = 1;
        return wgpuDeviceCreateTexture(dev, &d);
    }

    void resize(uint32_t nw, uint32_t nh) {
        w = nw;
        h = nh;
        if (blitBind) wgpuBindGroupRelease(blitBind);
        for (WGPUTextureView v : {depthView, farColorView, farDepthView})
            if (v) wgpuTextureViewRelease(v);
        for (WGPUTexture t : {depth, farColor, farDepth})
            if (t) wgpuTextureRelease(t);

        uint32_t lw = (w + kPixel - 1) / kPixel, lh = (h + kPixel - 1) / kPixel;
        WGPUTextureUsage sampled = WGPUTextureUsage_RenderAttachment | WGPUTextureUsage_TextureBinding;
        depth    = texture(w, h, WGPUTextureFormat_Depth32Float, WGPUTextureUsage_RenderAttachment);
        farColor = texture(lw, lh, fmt, sampled);
        farDepth = texture(lw, lh, WGPUTextureFormat_Depth32Float, sampled);
        depthView    = wgpuTextureCreateView(depth, nullptr);
        farColorView = wgpuTextureCreateView(farColor, nullptr);
        farDepthView = wgpuTextureCreateView(farDepth, nullptr);

        WGPUBindGroupEntry e[2]{};
        e[0].binding = 0; e[0].textureView = farColorView;
        e[1].binding = 1; e[1].textureView = farDepthView;
        WGPUBindGroupDescriptor d{};
        d.layout = blitLayout;
        d.entryCount = 2;
        d.entries = e;
        blitBind = wgpuDeviceCreateBindGroup(dev, &d);
    }

    // ---------- mantiq ----------
    void addClone(float x, float z) {
        if (clones.size() >= kMaxClones) return;
        float hue = std::fmod(clones.size() * 0.017f, 6.0f);
        auto ch = [hue](float n) {
            float k = std::fmod(n + hue, 6.0f);
            return 1.0f - std::max(0.0f, std::min({k, 4.0f - k, 1.0f}));
        };
        clones.push_back({{x, 0.45f, z, 0.45f}, {ch(5), ch(3), ch(1), 1}});
        cloneCount = (uint32_t)clones.size();
        dirty = true;
    }

    void addThousand() {
        for (int i = 1; i <= 1000; ++i) {
            float r = 0.6f * std::sqrt((float)i), a = i * 2.39996f;
            addClone(head.x + r * std::cos(a), head.z + r * std::sin(a));
        }
    }

    void reset() {
        head = last = {0, 0.55f, 0};
        clones.clear();
        cloneCount = 0;
        dirty = true;
    }

    void update(float dt) {
        fpsTime += dt;
        if (++fpsFrames && fpsTime >= 0.5f) {
            fps = fpsFrames / fpsTime;
            fpsFrames = 0;
            fpsTime = 0;
        }
        if (jx * jx + jy * jy < 0.0025f) return;
        float step = kSpeed * std::min(dt, 0.1f);
        head.x += jx * step;
        head.z += jy * step;
        dirty = true;
        float dx = head.x - last.x, dz = head.z - last.z, d = std::sqrt(dx * dx + dz * dz);
        while (d >= kStep) {
            last.x += dx * (kStep / d);
            last.z += dz * (kStep / d);
            addClone(last.x, last.z);
            dx = head.x - last.x;
            dz = head.z - last.z;
            d = std::sqrt(dx * dx + dz * dz);
        }
    }

    // ---------- sensor ----------
    void setSlider(float y) {
        Rect s = slider();
        float t = std::clamp(1.0f - (y - s.y) / s.h, 0.0f, 1.0f);
        radius = kMinRadius + t * (kMaxRadius - kMinRadius);
        dirty = true;
    }
    void touchDown(int id, float x, float y) {
        Rect s = slider();
        Rect grab{s.x - s.w, s.y - s.w * 0.5f, s.w * 3, s.h + s.w};
        if (resetBtn().hit(x, y)) reset();
        else if (addBtn().hit(x, y)) addThousand();
        else if (toggleBtn().hit(x, y)) { radiusOn = !radiusOn; sliderId = -1; dirty = true; }
        else if (radiusOn && grab.hit(x, y)) { sliderId = id; setSlider(y); }
        else if (joyId == -1) { joyId = id; joyX = x; joyY = y; jx = jy = 0; }
    }
    void touchMove(int id, float x, float y) {
        if (id == sliderId) setSlider(y);
        if (id != joyId) return;
        float dx = (x - joyX) / joyRadius(), dy = (y - joyY) / joyRadius();
        float l = std::sqrt(dx * dx + dy * dy);
        if (l > 1.0f) { dx /= l; dy /= l; }
        jx = dx;
        jy = dy;
    }
    void touchUp(int id) {
        if (id == sliderId) sliderId = -1;
        if (id == joyId) { joyId = -1; jx = jy = 0; }
    }
    void touchCancel() { joyId = sliderId = -1; jx = jy = 0; }

    // ---------- HUD ----------
    void box(float x, float y, float bw, float bh, float r, float g, float b, float a = 1.0f) {
        if (hud.size() >= kMaxHud) return;
        hud.push_back({{x / w * 2 - 1, 1 - y / h * 2, (x + bw) / w * 2 - 1, 1 - (y + bh) / h * 2},
                       {r, g, b, a}});
    }
    void text(float x, float y, float s, const std::string& str) {
        for (char c : str) {
            for (const Glyph& g : kFont)
                if (g.ch == c)
                    for (int row = 0; row < 7; ++row)
                        for (int col = 0; col < 5; ++col)
                            if ((g.row[row] >> (4 - col)) & 1)
                                box(x + col * s, y + row * s, s, s, 1, 1, 1);
            x += 6 * s;
        }
    }
    void circle(float cx, float cy, float rad, float r, float g, float b, float a) {
        const int n = 24;
        float sh = rad * 2 / n;
        for (int i = 0; i < n; ++i) {
            float dy = -rad + (i + 0.5f) * sh, hw = std::sqrt(rad * rad - dy * dy);
            box(cx - hw, cy - rad + i * sh, hw * 2, sh, r, g, b, a);
        }
    }
    void button(const Rect& r, const std::string& label, float cr, float cg, float cb) {
        float s = unit() * 0.9f;
        box(r.x, r.y, r.w, r.h, cr, cg, cb, 0.92f);
        text(r.x + (r.w - (label.size() * 6 - 1) * s) / 2, r.y + (r.h - 7 * s) / 2, s, label);
    }
    void buildHud() {
        hud.clear();
        float s = unit();
        text(w * 0.04f, h * 0.055f, s * 1.3f, "NUSXA " + std::to_string(cloneCount));
        text(w * 0.04f, h * 0.055f + s * 13, s, "FPS " + std::to_string((int)(fps + 0.5f)));
        button(resetBtn(), "RESET", 0.75f, 0.2f, 0.18f);
        button(addBtn(), "+1000", 0.2f, 0.35f, 0.75f);
        button(toggleBtn(), radiusOn ? "ON" : "OFF",
               radiusOn ? 0.12f : 0.4f, radiusOn ? 0.6f : 0.4f, radiusOn ? 0.3f : 0.4f);

        if (radiusOn) {
            Rect r = slider();
            float t = (radius - kMinRadius) / (kMaxRadius - kMinRadius);
            box(r.x, r.y, r.w, r.h, 0.15f, 0.18f, 0.28f, 0.85f);
            box(r.x, r.y + r.h * (1 - t), r.w, r.h * t, 0.2f, 0.6f, 1.0f, 0.9f);
            box(r.x - s * 2, r.y + r.h * (1 - t) - s * 2, r.w + s * 4, s * 4, 0.95f, 0.95f, 1.0f);
            text(r.x - s * 6, r.y - s * 11, s, "X " + std::to_string((int)(radius + 0.5f)));
        }

        float pr = joyRadius(), kr = pr * 0.38f;
        float cx = joyId == -1 ? w * 0.27f : joyX, cy = joyId == -1 ? h * 0.83f : joyY;
        circle(cx, cy, pr, 1, 1, 1, 0.15f);
        circle(cx + jx * pr, cy + jy * pr, kr, 0.25f, 0.85f, 1.0f, 0.9f);
    }

    // ---------- chizish ----------
    Mat4 viewProj() const {
        // Kamera sharning orqa-yuqorisida turadi va unga 45+ gradusda qaraydi
        float f = 1.0f / std::tan(28.0f * kPi / 180.0f), zn = 0.5f, zf = 400.0f;
        float aspect = (float)w / (float)h;
        Vec3 eye{head.x, head.y + 22.0f, head.z + 18.0f};
        float len = std::sqrt(22.0f * 22.0f + 18.0f * 18.0f);
        float uy = 18.0f / len, uz = -22.0f / len;      // kamera "tepa" vektori
        float by = 22.0f / len, bz = 18.0f / len;       // kamera "orqa" vektori
        Mat4 v{{1, 0, 0, 0,   0, uy, by, 0,   0, uz, bz, 0,
                -eye.x, -(uy * eye.y + uz * eye.z), -(by * eye.y + bz * eye.z), 1}};
        Mat4 p{};
        p.m[0] = f / aspect; p.m[5] = f; p.m[10] = zf / (zn - zf); p.m[11] = -1; p.m[14] = zf * zn / (zn - zf);
        Mat4 out{};
        for (int c = 0; c < 4; ++c)
            for (int r = 0; r < 4; ++r)
                for (int k = 0; k < 4; ++k)
                    out.m[c * 4 + r] += p.m[k * 4 + r] * v.m[c * 4 + k];
        return out;
    }

    void partition() {
        nearList.clear();
        farList.clear();
        nearList.push_back({{head.x, head.y, head.z, 0.7f}, {1.0f, 0.92f, 0.25f, 1}});
        float r2 = radius * radius;
        for (const Inst& c : clones) {
            float dx = c.pr[0] - head.x, dz = c.pr[2] - head.z;
            (radiusOn && dx * dx + dz * dz > r2 ? farList : nearList).push_back(c);
        }
        wgpuQueueWriteBuffer(q, nearInst, 0, nearList.data(), nearList.size() * sizeof(Inst));
        if (!farList.empty())
            wgpuQueueWriteBuffer(q, farInst, 0, farList.data(), farList.size() * sizeof(Inst));
        dirty = false;
    }

    void drawSpheres(WGPURenderPassEncoder rp, WGPURenderPipeline pipe, const Mesh& m,
                     WGPUBuffer inst, size_t n) {
        wgpuRenderPassEncoderSetPipeline(rp, pipe);
        wgpuRenderPassEncoderSetBindGroup(rp, 0, uBind, 0, nullptr);
        wgpuRenderPassEncoderSetVertexBuffer(rp, 0, m.v, 0, WGPU_WHOLE_SIZE);
        wgpuRenderPassEncoderSetVertexBuffer(rp, 1, inst, 0, n * sizeof(Inst));
        wgpuRenderPassEncoderSetIndexBuffer(rp, m.i, WGPUIndexFormat_Uint32, 0, WGPU_WHOLE_SIZE);
        wgpuRenderPassEncoderDrawIndexed(rp, m.count, (uint32_t)n, 0, 0, 0);
    }

    static WGPURenderPassEncoder begin(WGPUCommandEncoder enc, WGPUTextureView color,
                                       WGPUTextureView depthTarget) {
        WGPURenderPassColorAttachment ca{};
        ca.view = color;
        ca.depthSlice = WGPU_DEPTH_SLICE_UNDEFINED;
        ca.loadOp = WGPULoadOp_Clear;
        ca.storeOp = WGPUStoreOp_Store;
        ca.clearValue = {0.04, 0.05, 0.09, 1.0};
        WGPURenderPassDepthStencilAttachment da{};
        da.view = depthTarget;
        da.depthLoadOp = WGPULoadOp_Clear;
        da.depthStoreOp = WGPUStoreOp_Store;
        da.depthClearValue = 1.0f;
        WGPURenderPassDescriptor d{};
        d.colorAttachmentCount = 1;
        d.colorAttachments = &ca;
        d.depthStencilAttachment = &da;
        return wgpuCommandEncoderBeginRenderPass(enc, &d);
    }

    void render(WGPUTextureView screen) {
        if (dirty) partition();
        Uniforms u{};
        u.vp = viewProj();
        wgpuQueueWriteBuffer(q, uBuf, 0, &u, sizeof(u));
        buildHud();
        wgpuQueueWriteBuffer(q, hudBuf, 0, hud.data(), hud.size() * sizeof(HudBox));

        WGPUCommandEncoder enc = wgpuDeviceCreateCommandEncoder(dev, nullptr);
        bool drawFar = !farList.empty();
        if (drawFar) {
            WGPURenderPassEncoder rp = begin(enc, farColorView, farDepthView);
            drawSpheres(rp, farPipe, lo, farInst, farList.size());
            wgpuRenderPassEncoderEnd(rp);
            wgpuRenderPassEncoderRelease(rp);
        }
        WGPURenderPassEncoder rp = begin(enc, screen, depthView);
        if (drawFar) {
            wgpuRenderPassEncoderSetPipeline(rp, blitPipe);
            wgpuRenderPassEncoderSetBindGroup(rp, 0, blitBind, 0, nullptr);
            wgpuRenderPassEncoderDraw(rp, 3, 1, 0, 0);
        }
        drawSpheres(rp, nearPipe, hi, nearInst, nearList.size());
        wgpuRenderPassEncoderSetPipeline(rp, hudPipe);
        wgpuRenderPassEncoderSetVertexBuffer(rp, 0, hudBuf, 0, hud.size() * sizeof(HudBox));
        wgpuRenderPassEncoderDraw(rp, 6, (uint32_t)hud.size(), 0, 0);
        wgpuRenderPassEncoderEnd(rp);
        wgpuRenderPassEncoderRelease(rp);

        WGPUCommandBuffer cmd = wgpuCommandEncoderFinish(enc, nullptr);
        wgpuQueueSubmit(q, 1, &cmd);
        wgpuCommandBufferRelease(cmd);
        wgpuCommandEncoderRelease(enc);
    }
};
