#ifndef USUL_USE_GPU

// Handles T2T, T2S, and S2T subtraction natively via modulo broadcasting
static constexpr const char *KsubKernel = R"(
@group(0) @binding(0) var<storage, read> a: array<{{precision}}>;
@group(0) @binding(1) var<storage, read> b: array<{{precision}}>;
@group(0) @binding(2) var<storage, read_write> out: array<{{precision}}>;

@compute @workgroup_size({{workgroupSize}})
fn main(@builtin(global_invocation_id) id: vec3<u32>) {
    let i = id.x;
    if (i < arrayLength(&out)) {
        out[i] = a[i % arrayLength(&a)] - b[i % arrayLength(&b)];
    }
}
)";

// Handles T2T, T2S, and S2T element-wise multiplication natively
static constexpr const char *KmulKernel = R"(
@group(0) @binding(0) var<storage, read> a: array<{{precision}}>;
@group(0) @binding(1) var<storage, read> b: array<{{precision}}>;
@group(0) @binding(2) var<storage, read_write> out: array<{{precision}}>;

@compute @workgroup_size({{workgroupSize}})
fn main(@builtin(global_invocation_id) id: vec3<u32>) {
    let i = id.x;
    if (i < arrayLength(&out)) {
        out[i] = a[i % arrayLength(&a)] * b[i % arrayLength(&b)];
    }
}
)";

#endif