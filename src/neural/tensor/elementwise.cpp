#include "gpu.hpp"
#include "gpu/kernels/addition.hpp"
#include <gpu.hpp>
#include <span>
#include <usul.hpp>
#include <xtensor.hpp>
#include <algorithm>
#include <cstdint>
#include <string>
#include <stdexcept>
#include "usul.hpp"
#include "gpu/kernels/dot.hpp"

/// ELEMENT-WISE MULTIPLICATION
// tensor to tensor
namespace Usul {

Tensor Tensor::operator*(const Tensor &other) const {
  auto this_ptr = this->heart;
  auto other_ptr = other.heart;

  Tensor result(this->heart->data * other.heart->data);
  result.heart->children = {this_ptr, other_ptr};
  std::weak_ptr<Heart> result_ptr = result.heart;

  result.heart->backwards = [this_ptr, other_ptr, result_ptr]() {
    if (auto result_heart = result_ptr.lock()) {
      this_ptr->gradients += result_heart->gradients * other_ptr->data;
      other_ptr->gradients += result_heart->gradients * this_ptr->data;
    } };

  // NOTE - initing like this copies the tensor
  auto t = {this_ptr, other_ptr};
  Node n(OP::OP_HADAMARD, result, t);
  // then we feed that node into our compute graph that stores it.
  State::ComputeGraph.publish(n);
  return result;
}

Tensor Tensor::operator%(const Tensor &other) const {

  static UsulGPU gpu_instance;
  gpu::Context &ctx = gpu_instance.ctx;
  wgpu::Limits actual{};

  if (!ctx.device.GetLimits(&actual)) {
    throw std::runtime_error("Failed to query device limits");
  }

  std::cout << "Device maxBufferSize: "
            << actual.maxBufferSize / (1024.0 * 1024.0)
            << " MiB\n";

  std::cout << "Device maxStorageBufferBindingSize: "
            << actual.maxStorageBufferBindingSize / (1024.0 * 1024.0)
            << " MiB\n";

  auto this_ptr = this->heart;
  auto other_ptr = other.heart;

  // Dot product currently supports two-dimensional tensors.
  if (this_ptr->data.dimension() != 2 ||
      other_ptr->data.dimension() != 2) {
    throw std::runtime_error("Dot product requires two-dimensional tensors");
  }

  auto this_shape = this_ptr->data.shape();
  auto other_shape = other_ptr->data.shape();

  const uint32_t M = static_cast<uint32_t>(this_shape[0]);
  const uint32_t K = static_cast<uint32_t>(this_shape[1]);
  const uint32_t N = static_cast<uint32_t>(other_shape[1]);

  // Ensure the inner dimensions are compatible.
  if (K != other_shape[0]) {
    throw std::runtime_error("Dot product tensor dimensions do not match");
  }

  if (M == 0 || K == 0 || N == 0) {
    throw std::runtime_error("Dot product does not support empty tensors");
  }

  const size_t this_size = this_ptr->data.size();
  const size_t other_size = other_ptr->data.size();
  const size_t out_size = static_cast<size_t>(M) * N;

  // The output has the shape M x N.
  xt::xarray<float> out_host =
      xt::zeros<float>({M, N});

  gpu::Tensor this_dev = gpu::createTensor(
      ctx,
      gpu::Shape{this_size},
      gpu::kf32,
      std::span<const float>(this_ptr->data.data(), this_size));

  gpu::Tensor other_dev = gpu::createTensor(
      ctx,
      gpu::Shape{other_size},
      gpu::kf32,
      std::span<const float>(other_ptr->data.data(), other_size));

  gpu::Tensor out_dev = gpu::createTensor(
      ctx,
      gpu::Shape{out_size},
      gpu::kf32);

  // The kernel uses an 8 x 8 workgroup.
  constexpr uint32_t kWorkgroupSize = 64;
  constexpr uint32_t kWorkgroupWidth = 8;

  // Calculate dispatch dimensions from the output matrix dimensions.
  const uint64_t totalWorkgroupsX =
      (static_cast<uint64_t>(N) + kWorkgroupWidth - 1) / kWorkgroupWidth;

  const uint64_t totalWorkgroupsY =
      (static_cast<uint64_t>(M) + kWorkgroupWidth - 1) / kWorkgroupWidth;

  const uint32_t maxWorkgroups =
      actual.maxComputeWorkgroupsPerDimension;

  std::cout << "Max compute workgroups per dimension: "
            << maxWorkgroups << '\n';

  if (totalWorkgroupsX == 0 ||
      totalWorkgroupsY == 0 ||
      totalWorkgroupsX > maxWorkgroups ||
      totalWorkgroupsY > maxWorkgroups) {
    throw std::runtime_error("Tensor requires too many GPU workgroups");
  }

  const uint32_t workgroupsX =
      static_cast<uint32_t>(totalWorkgroupsX);

  const uint32_t workgroupsY =
      static_cast<uint32_t>(totalWorkgroupsY);

  // Inject the matrix dimensions into the WGSL source.
  std::string shaderSource = KdotKernel;

  auto replaceShape = [&shaderSource](
                          const std::string &placeholder,
                          uint32_t value) {
    const auto position = shaderSource.find(placeholder);

    if (position == std::string::npos) {
      throw std::runtime_error("Missing dot shader dimension placeholder");
    }

    shaderSource.replace(
        position,
        placeholder.size(),
        std::to_string(value));
  };

  replaceShape("{{M}}", M);
  replaceShape("{{K}}", K);
  replaceShape("{{N}}", N);

  // Create the GPU kernel using the 2D dispatch dimensions.
  gpu::Kernel kernel = gpu::createKernel(
      ctx,
      gpu::WGSL{
          std::move(shaderSource),
          kWorkgroupSize,
          gpu::kf32},
      gpu::Bindings{
          gpu::read(this_dev),
          gpu::read(other_dev),
          gpu::readWrite(out_dev)},
      {workgroupsX, workgroupsY, 1});

  // Dispatch the GPU computation.
  gpu::Future dispatched = gpu::dispatchKernel(ctx, kernel);
  gpu::wait(ctx, dispatched);

  // Read the result back into host memory.
  gpu::Future readback = gpu::toCPU(
      ctx,
      out_dev,
      std::span<float>(out_host.data(), out_size));

  gpu::wait(ctx, readback);

  Tensor result(out_host);

  result.heart->children = {this_ptr, other_ptr};

  std::weak_ptr<Heart> result_ptr = result.heart;

  result.heart->backwards = [this_ptr, other_ptr, result_ptr]() {
    if (auto result_heart = result_ptr.lock()) {
      this_ptr->gradients += xt::linalg::dot(
          result_heart->gradients,
          xt::transpose(other_ptr->data));

      other_ptr->gradients += xt::linalg::dot(
          xt::transpose(this_ptr->data),
          result_heart->gradients);
    }
  };

  // Publish the operation to the compute graph.
  auto t = {this_ptr, other_ptr};
  Node n(OP::OP_DOT, result, t);
  State::ComputeGraph.publish(n);

  return result;
}

// tensor * 1.0
Tensor Tensor::operator*(float other) const {
  auto this_ptr = this->heart;

  Tensor result(this->heart->data * other);
  std::weak_ptr<Heart> result_ptr = result.heart;

  result.heart->backwards = [this_ptr, result_ptr, other]() {
    if (auto result_heart = result_ptr.lock()) {
      this_ptr->gradients += result_heart->gradients * other;
  } };
  // once everything is done, we need to make a node.
  auto t = {this_ptr};
  Node n(OP::OP_HADAMARD, result, t);
  // then we feed that node into our compute graph that stores it.
  State::ComputeGraph.publish(n);
  return result;
}

// 1.0 * tensor
Tensor operator*(float lhs, const Tensor &rhs) {
  auto rhs_ptr = rhs.heart;
  Tensor result(lhs * rhs.heart->data);
  std::weak_ptr<Heart> result_ptr = result.heart;

  result.heart->backwards = [rhs_ptr, result_ptr, lhs]() {
    if (auto result_heart = result_ptr.lock()) {
      rhs_ptr->gradients += result_heart->gradients * lhs;
  } };
  // once everything is done, we need to make a node.
  auto t = {rhs_ptr};
  Node n(OP::OP_HADAMARD, result, t);
  // then we feed that node into our compute graph that stores it.
  State::ComputeGraph.publish(n);
  return result;
}
} // namespace Usul