#include <cstddef>
#include <cstdint>
#include <fstream>
#include "neural/tensor.hpp" // Ensure Tensor is visible

namespace Usul {

uint32_t read_int32(std::ifstream &file);

Tensor read_idx3(const std::string &path, uint32_t out_rows, uint32_t out_cols);

Tensor read_idx1(const std::string &path);

} // namespace Usul