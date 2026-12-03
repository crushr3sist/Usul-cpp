#pragma once

#include <usul.hpp>

namespace Usul {
inline Tensor generate_random_matrix(const std::vector<int> &shape, double low, double high) {
  auto random_expression = xt::random::rand<double>(shape, low, high);
  Tensor _(random_expression);
  return _;
}

class DenseLayer {
  // this is a dense layer
  // it provides the bias and everything already, only problem is, we need it to reflect its tensor frontend. 

public:
  Usul::Tensor weights;
  Usul::Tensor biases;

  DenseLayer(int inputs, int neurons) {
    weights = Usul::generate_random_matrix({inputs, neurons}, -1.0, 1.0);
    biases = Usul::generate_random_matrix({1, neurons}, -1.0, 1.0);
  }

  Usul::Tensor forward(const Usul::Tensor &X) const {
    // This triggers your operator overloads.
    // No math happens. It just pushes DOT and ADD to the ComputeGraph.
    return (X % weights) + biases;
  }
  void step (float lr){
    weights.step(lr);
    biases.step(lr);
  }
};

class Layer {

public:
  Layer() = default;
  std::vector<Tensor> neurons;

  Layer(size_t size) {
    for (size_t i = 0; i < size; i++) {
      neurons.emplace_back(Tensor());
    }
  }
};
} // namespace Usul