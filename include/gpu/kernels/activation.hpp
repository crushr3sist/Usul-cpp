
static constexpr const char *KreluKernel = R"(
@group(0) @binding(0) var<storage, read> a: array<{{precision}}>;
@group(0) @binding(1) var<storage, read_write> out: array<{{precision}}>;

@compute @workgroup_size({{workgroupSize}})
fn main(@builtin(global_invocation_id) id: vec3<u32>) {
    let i = id.x;
    if (i < arrayLength(&out)) {
        out[i] = max(0.0, a[i]);
    }
}
)";

static constexpr const char *KreluPrimeKernel = R"(
@group(0) @binding(0) var<storage, read> a: array<{{precision}}>;
@group(0) @binding(1) var<storage, read_write> out: array<{{precision}}>;

@compute @workgroup_size({{workgroupSize}})
fn main(@builtin(global_invocation_id) id: vec3<u32>) {
    let i = id.x;
    if (i < arrayLength(&out)) {
        out[i] = select(0.0, 1.0, a[i] > 0.0);
    }
}
)";

static constexpr const char *KsigmoidKernel = R"(
@group(0) @binding(0) var<storage, read> a: array<{{precision}}>;
@group(0) @binding(1) var<storage, read_write> out: array<{{precision}}>;

@compute @workgroup_size({{workgroupSize}})
fn main(@builtin(global_invocation_id) id: vec3<u32>) {
    let i = id.x;
    if (i < arrayLength(&out)) {
        out[i] = 1.0 / (1.0 + exp(-a[i]));
    }
}
)";