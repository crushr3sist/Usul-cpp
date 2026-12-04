#include <webgpu/webgpu.h>
#include <gpu.hpp>

#include <stdexcept>
#include <iostream>

namespace Usul {

#ifndef USUL_USE_GPU

struct UsulGPU {

  // Create a GPU context with the adapter's supported buffer limits.
  static gpu::Context createGPUContext() {
    auto probe = gpu::createContext();

    wgpu::Limits supported{};

    if (!probe.adapter.GetLimits(&supported)) {
      throw std::runtime_error("Failed to query adapter limits");
    }

    // Request the maximum supported limits from Dawn.
    wgpu::Limits required{};

    required.maxBufferSize = supported.maxBufferSize;
    required.maxStorageBufferBindingSize =
        supported.maxStorageBufferBindingSize;

    gpu::ContextOptions options{};
    options.requiredLimits = required;

    return gpu::createContext(options);
  }

  // Initialise the context only once, with the requested limits.
  gpu::Context ctx = createGPUContext();


  
  
};

#endif

} // namespace Usul