#include <gpu.hpp>
#include <span>
#include <usul.hpp>
#include <xtensor.hpp>
#include <algorithm>
#include <cstdint>
#include <string>
#include <stdexcept>
#include <gpu/kernels/addition.hpp>
/// ADDITION
// tensor to tensor

namespace Usul {

Tensor Tensor::operator+(const Tensor &other) const {

  // gpu context - using your static struct so it doesn't crash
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

  // copy our this pointer
  auto this_ptr = this->heart;
  // copy our other pointer
  auto other_ptr = other.heart;

  // generating the tensor using minimal data
  auto this_shape = this_ptr->data.shape();
  auto other_shape = other_ptr->data.shape();

  auto this_size = this_shape[0] * this_shape[1];
  auto other_size = other_shape[0] * other_shape[1];

  // FIX: Just make an empty array for the output to land in
  xt::xarray<float> out_host = xt::zeros<float>(this_shape);

  // FIX: Pass your actual data pointers instead of creating new ones()
  gpu::Tensor this_dev = gpu::createTensor(ctx, gpu::Shape{this_size}, gpu::kf32, std::span<const float>(this_ptr->data.data(), this_size));
  gpu::Tensor other_dev = gpu::createTensor(ctx, gpu::Shape{other_size}, gpu::kf32, std::span<const float>(other_ptr->data.data(), other_size));
  gpu::Tensor out_dev = gpu::createTensor(ctx, gpu::Shape{this_size}, gpu::kf32);

  constexpr uint32_t kWorkgroupSize = 64;

  // Calculate the total number of workgroups needed.
  const uint64_t totalWorkgroups =
      (static_cast<uint64_t>(this_size) + kWorkgroupSize - 1) / kWorkgroupSize;

  // Get the actual device limit for compute dispatches.
  const uint32_t maxWorkgroups =
      actual.maxComputeWorkgroupsPerDimension;

  std::cout << "Max compute workgroups per dimension: "
            << maxWorkgroups << '\n';

  if (totalWorkgroups == 0 || maxWorkgroups == 0) {
    throw std::runtime_error("Invalid GPU dispatch dimensions");
  }

  // Split the dispatch into a 2D grid.
  const uint32_t workgroupsX =
      static_cast<uint32_t>(
          std::min<uint64_t>(totalWorkgroups, maxWorkgroups));

  const uint32_t workgroupsY =
      static_cast<uint32_t>(
          (totalWorkgroups + workgroupsX - 1) / workgroupsX);

  // Ensure both dispatch dimensions are within the device limits.
  if (workgroupsY > maxWorkgroups) {
    throw std::runtime_error("Tensor requires too many GPU workgroups");
  }

  // Inject the actual X dimension into the WGSL source.
  // This ensures the shader's linear indexing matches the dispatch grid.
  std::string shaderSource = KaddT2TKernel;

  std::println("shader source: {}", shaderSource);

  const std::string placeholder = "{{workgroupsX}}";
  const auto position = shaderSource.find(placeholder);

  if (position == std::string::npos) {
    throw std::runtime_error("Missing workgroupsX shader placeholder");
  }

  shaderSource.replace(
      position,
      placeholder.size(),
      std::to_string(workgroupsX));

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

  // Wait for the GPU computation to complete.
  gpu::wait(ctx, dispatched);

  // Read the result back into host memory.
  gpu::Future readback = gpu::toCPU(
      ctx,
      out_dev,
      std::span<float>(out_host.data(), this_size));

  gpu::wait(ctx, readback);

  Tensor result(out_host);

  // NOTE - ABOVE IS BEING GPU'D

  // setting the children in
  result.heart->children = {this_ptr, other_ptr};
  // result can be chucked in because it is a conduit, it is a hollow utterance of the data that is hidden behind out heart struct shared_ptr
  std::weak_ptr<Heart> result_ptr = result.heart;

  result.heart->backwards = [this_ptr, other_ptr, result_ptr]() {
    if (auto result_heart = result_ptr.lock()) {
      auto this_local = result_heart->gradients;
      auto other_local = result_heart->gradients;
      if (other_ptr->data.dimension() > 0 && other_ptr->data.shape(0) == 1 && result_heart->data.shape(0) > 1) {
        other_local = xt::sum(result_heart->gradients, {0});
      }
      if (this_ptr->data.dimension() > 0 && this_ptr->data.shape(0) == 1 && result_heart->data.shape(0) > 1) {
        this_local = xt::sum(result_heart->gradients, {0});
      }
      this_ptr->gradients += this_local;
      other_ptr->gradients += other_local;
    }
  };
  Node n(OP::OP_ADD, result, result.heart->children);
  State::ComputeGraph.publish(n);
  return result;
}

// tensor + 1.0
/// correct.
Tensor Tensor::operator+(float other) const {
  auto this_ptr = this->heart;

  Tensor result(this->heart->data + other);
  std::weak_ptr<Heart> result_ptr = result.heart;

  result.heart->backwards = [this_ptr, result_ptr]() {
    if (auto result_heart = result_ptr.lock()) {
      this_ptr->gradients += result_heart->gradients;
    }
  };
  std::vector<std::shared_ptr<Heart>> t = {this_ptr};
  Node n(OP::OP_ADD, result, t);

  State::ComputeGraph.publish(n);
  return result;
}

// 1.0 + tensor
Tensor operator+(float lhs, const Tensor &rhs) {
  auto rhs_ptr = rhs.heart;
  Tensor result(lhs + rhs.heart->data);
  std::weak_ptr<Heart> result_ptr = result.heart;

  result.heart->backwards = [rhs_ptr, result_ptr]() {
    if (auto result_heart = result_ptr.lock()) {
      rhs_ptr->gradients += result_heart->gradients;
  } };

  std::vector<std::shared_ptr<Heart>> t = {rhs_ptr};

  Node n(OP::OP_ADD, result, t);

  State::ComputeGraph.publish(n);
  return result;
}
} // namespace Usul
