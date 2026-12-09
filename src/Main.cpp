#include <iostream>
#include <vector>
#include <cmath>
#include <SNN/Matrix.h>
#include <SNN/NeuralNetwork.h>

int main()
{
    // RGB Value of Elderberry
    constexpr uint32_t InputRows = 1;
    constexpr uint32_t InputColumns = 3;

    // Probability it is ripe
    constexpr uint32_t OutputColumns = 1;

    // Black elderberries are ripe
    std::vector<SNN::TrainingPacket> trainingData;
    trainingData.push_back(SNN::TrainingPacket{
        SNN::Matrix(InputColumns, OutputColumns, 0.0f, 0.0f, 0.0f),
        SNN::Matrix(InputRows, OutputColumns, 1.0f)
    });

    // Red elderberries are unripe
    trainingData.push_back(SNN::TrainingPacket{
        SNN::Matrix(InputColumns, OutputColumns, 1.0f, 0.0f, 0.0f),
        SNN::Matrix(InputRows, OutputColumns, 0.0f)
    });

    SNN::NeuralNetwork nn = SNN::NeuralNetwork(InputRows, InputColumns, OutputColumns);
    SNN::Matrix input = SNN::Matrix(InputRows, InputColumns,
        0.0f, 0.0f, 0.0f
    );

    std::cout << "Fruit Redness: ";
    std::cin >> input[0];

    std::cout << "Fruit Greeness: ";
    std::cin >> input[1];

    std::cout << "Fruit Blueness: ";
    std::cin >> input[2];

    nn.Train(trainingData);

    std::cout << "Probability it is ripe: " << nn.Run(input)[0] * 100.0f << "%\n";
}
