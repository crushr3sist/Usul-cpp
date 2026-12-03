
#pragma once

static constexpr const char *KdotKernel = R"(
const M: u32 = {{M}}u;
const K: u32 = {{K}}u;
const N: u32 = {{N}}u;

@group(0) @binding(0) var<storage, read> a: array<{{precision}}>;
@group(0) @binding(1) var<storage, read> b: array<{{precision}}>;
@group(0) @binding(2) var<storage, read_write> out: array<{{precision}}>;

@compute @workgroup_size(8, 8)
fn main(@builtin(global_invocation_id) id: vec3<u32>) {
    let col = id.x;
    let row = id.y;

    if (row < M && col < N) {
        var sum: {{precision}} = 0.0;

        for (var k = 0u; k < K; k = k + 1u) {
            sum = sum + a[row * K + k] * b[k * N + col];
        }

        out[row * N + col] = sum;
    }
}
)";
