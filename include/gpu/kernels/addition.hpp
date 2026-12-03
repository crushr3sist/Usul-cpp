#pragma once

static constexpr const char *KaddT2TKernel = R"(
@group(0) @binding(0) var<storage, read> a: array<{{precision}}>;
@group(0) @binding(1) var<storage, read> b: array<{{precision}}>;
@group(0) @binding(2) var<storage, read_write> out: array<{{precision}}>;

@compute @workgroup_size({{workgroupSize}})
fn main(@builtin(global_invocation_id) id: vec3<u32>) {

    // Flatten the 2D dispatch grid into one linear tensor index.
    // The X dimension contains workgroupsX * 64 invocations.
    let i = id.x + id.y * {{workgroupsX}}u * 64u;

    if (i < arrayLength(&out)) {
        out[i] = a[i % arrayLength(&a)] + b[i % arrayLength(&b)];
    }
}
)";

static constexpr const char *KaddT2SKernel = R"(
@group(0) @binding(0) var<storage, read> a: array<{{precision}}>;
@group(0) @binding(1) var<storage, read> b: array<{{precision}}>;
@group(0) @binding(2) var<storage, read_write> out: array<{{precision}}>;

@compute @workgroup_size({{workgroupSize}})
fn main(@builtin(global_invocation_id) id: vec3<u32>) {
    let i = id.x;
    if (i < arrayLength(&out)) {
        out[i] = a[i] + b[0];
    }
}
)";

static constexpr const char *KaddS2TKernel = R"(
@group(0) @binding(0) var<storage, read> a: array<{{precision}}>;
@group(0) @binding(1) var<storage, read> b: array<{{precision}}>;
@group(0) @binding(2) var<storage, read_write> out: array<{{precision}}>;

@compute @workgroup_size({{workgroupSize}})
fn main(@builtin(global_invocation_id) id: vec3<u32>) {
    let i = id.x;
    if (i < arrayLength(&out)) {
        out[i] = a[0] + b[i];
    }
}
)";
