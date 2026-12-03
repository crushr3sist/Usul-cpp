#pragma once
#include <cstddef>
#include <vector>
#include <xtensor/core/xmath.hpp>
#include <xtensor/containers/xarray.hpp>
#include <xtensor/containers/xadapt.hpp>
#include <xtensor/io/xio.hpp>
#include <memory>
#include <xtensor/utils/xutils.hpp>

namespace Usul {

struct Heart {
  // we need to move the data here.
  // these can be turned into a struct which can then be made into a shared pointer mutable std::shared_ptr<xt::xarray<float>> data;
  mutable xt::xarray<float> data;
  mutable xt::xarray<float> gradients;
  std::function<void()> backwards;
  std::vector<std::shared_ptr<Heart>> children;
};

class Tensor {

public:
  // these many constructors, just so it doesnt have a sook when its not put into curly brace parameters.
  Tensor(xt::xarray<float> data);
  // single depth
  Tensor(xt::nested_initializer_list_t<float, 1> data)
      : Tensor(xt::xarray<float>(data)) {}
  // float depth
  Tensor(xt::nested_initializer_list_t<float, 2> data)
      : Tensor(xt::xarray<float>(data)) {}
  // triple depth
  Tensor(xt::nested_initializer_list_t<float, 3> data)
      : Tensor(xt::xarray<float>(data)) {}
  // quadruple depth
  Tensor(xt::nested_initializer_list_t<float, 4> data)
      : Tensor(xt::xarray<float>(data)) {}

  // empty operator
  Tensor() = default;

  // our __str__ method overload.
  friend std::ostream &operator<<(std::ostream &os, const Tensor &t) {
    os << "Tensor(" << t.heart->data << ", " << "shape=" << t.shape() << ")\n";
    return os;
  }

  // define the type xtensor uses for its shape vectors
  using shapeType = typename xt::xarray<float>::shape_type;

  // we're using proxy pattern for seperating the view from the logic
  struct shapeView {
    const shapeType &raw_shape;
    friend std::ostream &operator<<(std::ostream &os, const shapeView &sv) {
      os << "(";
      for (size_t i = 0; i < sv.raw_shape.size(); i++) {
        os << sv.raw_shape[i];
        if (i < sv.raw_shape.size() - 1)
          os << ",";
      }
      if (sv.raw_shape.size() == 1) {
        os << ",";
      }
      os << ")";
      return os;
    }

    // we are now going to allow implicit casting to vector or sizing lookups
    operator std::vector<size_t>() const {
      return {raw_shape.begin(), raw_shape.end()};
    }
    auto begin() const { return raw_shape.begin(); }
    auto end() const {
      return raw_shape.end();
    }
    size_t size() const { return raw_shape.size(); }

    size_t operator[](size_t index) const { return raw_shape[index]; }
  };

  // addition
  Tensor operator+(const Tensor &other) const;
  // addition scalar rhs
  Tensor operator+(float other) const;
  // addition scalar lhs
  friend Tensor operator+(float lhs, const Tensor &rhs);

  // element wise
  Tensor operator*(const Tensor &other) const;
  // element wise scalar rhs
  Tensor operator*(float other) const;
  // element wise scalar lhs
  friend Tensor operator*(float lhs, const Tensor &rhs);

  // dot product
  Tensor operator%(const Tensor &other) const;

  // subtract
  Tensor operator-(const Tensor &other) const;
  // subtract scalar rhs
  Tensor operator-(float other) const;
  // subtract scalar lhs
  friend Tensor operator-(float lhs, const Tensor &rhs);

  // auxilary operations
  Tensor operator-();
  Tensor exponential();
  Tensor max(float value);
  Tensor mean();
  Tensor transpose();
  Tensor reshape(std::vector<int> shape);

  Tensor sum();
  Tensor sum(std::vector<std::size_t> axes);

  [[nodiscard]] shapeView shape() const {
    return shapeView{heart->data.shape()};
  }

  // access operator
  float &operator[](size_t index) {
    return this->heart->data[index];
  }

  // activation functions
  Tensor ReLU();
  Tensor ReLU_prime();
  Tensor Sigmoid();
  Tensor Sigmoid_prime();

  // loss functions
  Tensor MSE(const Tensor &Y_true);
  Tensor MSE_Prime();

  Tensor BGD();
  Tensor BGD_prime();
  Tensor SGD();
  Tensor SGD_prime();

  // backwards
  void backwards();
  void step(float LR);
  Tensor grad();

private:
  // these can be turned into a struct which can then be made into a shared pointer
  mutable std::shared_ptr<Usul::Heart> heart;
};
}; // namespace Usul