#include <bit>
#include <usul.hpp>

namespace Usul {

// read_int32 stays exactly the same
std::uint32_t read_int32(std::ifstream &file) {
  std::uint32_t val = 0;
  file.read(reinterpret_cast<char *>(&val), sizeof(val));
  return std::byteswap(val);
}

Tensor read_idx3(const std::string &path, std::uint32_t out_rows, std::uint32_t out_cols) {
  std::ifstream file(path, std::ios::binary);
  if (!file.is_open())
    throw std::runtime_error("Cannot open file: " + path);

  std::uint32_t magic = read_int32(file);
  if (magic != 2051)
    throw std::runtime_error("Invalid IDX3 magic: " + std::to_string(magic));

  std::uint32_t num_images = read_int32(file);
  out_rows = read_int32(file);
  out_cols = read_int32(file);
  std::uint32_t image_size = out_rows * out_cols;

  // Allocate contiguous float matrix
  xt::xarray<float> images = xt::zeros<float>({(size_t)num_images, (size_t)image_size});
  std::vector<std::uint8_t> buffer(image_size);

  for (std::uint32_t i = 0; i < num_images; ++i) {
    file.read(reinterpret_cast<char *>(buffer.data()), image_size);
    for (std::uint32_t j = 0; j < image_size; ++j) {
      images(i, j) = static_cast<float>(buffer[j]) / 255.0f; // Normalize to 0.0 - 1.0
    }
  }

  return Tensor(images);
}

Tensor read_idx1(const std::string &path) {
  std::ifstream file(path, std::ios::binary);
  if (!file.is_open())
    throw std::runtime_error("Cannot open file: " + path);

  uint32_t magic = read_int32(file);
  if (magic != 2049)
    throw std::runtime_error("Invalid IDX1 magic: " + std::to_string(magic));

  uint32_t num_items = read_int32(file);
  std::vector<uint8_t> buffer(num_items);
  file.read(reinterpret_cast<char *>(buffer.data()), num_items);

  // Allocate contiguous float column vector
  xt::xarray<float> labels = xt::zeros<float>({(size_t)num_items, 1ul});
  for (uint32_t i = 0; i < num_items; ++i) {
    labels(i, 0) = static_cast<float>(buffer[i]);
  }

  return Tensor(labels);
}

} // namespace Usul