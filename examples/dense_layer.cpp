
#include "neural/layers/layers.hpp"
#include <usul.hpp>
using namespace std;

int main() {
  double LR = 0.5;
  int EPOCH = 100;
  // lets write the forward pass

  Usul::Tensor X = {
      {0.0, 0.0}, // this is what we're feeding it
      {0.0, 1.0},
      {1.0, 0.0},
      {1.0, 1.0},
  };

  // this is what we're after
  Usul::Tensor Y_true = {
      0.0, // xor{0.0, 0.0} = 0.0
      1.0, // xor{0.0, 1.0} = 1.0
      1.0, // xor{1.0, 0.0} = 1.0
      0.0  // xor{1.0, 1.0} = 0.0
  };

  Y_true.reshape({4, 1});

  // we are now going to create a single layer, double neuron network
  // each layer will have a bias and weights tensor.
  Usul::DenseLayer layer1(2, 4);
  Usul::DenseLayer layer2(4, 1);

  // this is the training loop
  for (int i = 0; i < EPOCH; i++) {
    // so lets do one forward pass
    // first layer
    auto Z1 = layer1.forward(X);
    auto A = Z1.ReLU();
    // second layer
    auto Z2 = layer2.forward(A);

    // activation
    // should be - auto S = Z2.activate(Activate::Sigmoid);
    auto S = Z2.Sigmoid();
    // Loss
    // should be - auto Loss = S.loss(Loss::MSE);

    auto loss = (S - Y_true) * (S - Y_true);
    loss = loss.mean();

    cout << "Loss: " << loss << "\n";
    cout << "guesses: " << "\n"
         << S << "\n";
    cout << "should be: " << Y_true << "\n";

    loss.backwards();

    layer1.step(LR);
    layer2.step(LR);
    Usul::State::ComputeGraph.clear();
  }
}