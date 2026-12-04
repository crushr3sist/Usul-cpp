
#include <usul.hpp>
using namespace std;

void print_mnist(Usul::Tensor &images, size_t image_index) {
  // A gradient of characters from dark to light
  const char *shades = " .:-=+*#%@";

  std::cout << "\n--- MNIST Image Index: " << image_index << " ---\n";

  for (int y = 0; y < 28; y++) {
    for (int x = 0; x < 28; x++) {
      // Grab the normalized 0.0 - 1.0 float
      float pixel = images[image_index * 784 + (y * 28 + x)];

      // Map the float to an index between 0 and 9
      int shade_idx = static_cast<int>(pixel * 9.9f);

      // Print the character twice to fix the vertical terminal stretching
      std::cout << shades[shade_idx] << shades[shade_idx];
    }
    std::cout << "\n";
  }
  std::cout << "------------------------------\n";
}

int main() {

  Usul::Tensor A = {1.0, 2.0, 3.0};
  Usul::Tensor B = {3.0, 4.0, 5.0};

  auto addition = A + B;
  // auto subtraction = A - B;
  // auto hadamard = A * B;
  // auto dot = A % B;

  // double LR = 0.1;
  // int EPOCH = 1000;
  // // lets write the forward pass

  // // okay so we need a layer of inputs, which is 784
  // Usul::DenseLayer Input(784, 784);
  // // we need it to go through two hidden layers
  // Usul::DenseLayer H1(784, 256);
  // // lets narrow our inputs
  // Usul::DenseLayer H2(256, 128);
  // // then we need an output
  // Usul::DenseLayer Output(128, 10);

  // // now we need to load our data into our tensors
  // auto training_imgs = Usul::read_idx3("../data/archive/train-images.idx3-ubyte", 0, 1);
  // auto training_lbls = Usul::read_idx1("../data/archive/train-labels.idx1-ubyte");
  // cout << training_imgs;

  // print_mnist(training_imgs, 0);

  // for (size_t i = 0; i < EPOCH; i++) {
  //   // now we can do our forward pass.
  //   // okay so we have an image, and now we need to just feed it forward doing relus.
  //   auto Z1 = Input.forward(training_imgs);
  //   auto Z2 = H1.forward(Z1);

  //   auto Z3 = H2.forward(Z2);

  //   auto S = Z3.Sigmoid();

  //   auto loss = (S - training_lbls) * (S - training_lbls);

  //   // the loss and sigmoid output need to be compatible shapes

  //   std::cout << "S:" << S.shape() << "x" << training_lbls.shape() << ":loss" << "\n";

  //   loss = loss.mean();

  //   cout << "Loss: " << loss << "\n";
  //   cout << "guesses: " << "\n"
  //        << S << "\n";
  //   cout << "should be: " << training_lbls << "\n";

  //   loss.backwards();

  //   Input.step(LR);
  //   H1.step(LR);
  //   H2.step(LR);
  //   Output.step(LR);

  //   Usul::State::ComputeGraph.clear();
  // }
}