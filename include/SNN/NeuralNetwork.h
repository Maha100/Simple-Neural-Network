#include <iostream>
#include <vector>
#include <cmath>
#include <SNN/Matrix.h>

namespace SNN
{

    struct Parameters
    {
        SNN::Matrix Weight;
        SNN::Matrix Bias;
    };

    struct TrainingPacket
    {
        SNN::Matrix Input;
        SNN::Matrix Output;
    };

    class NeuralNetwork
    {
    public:
        NeuralNetwork();
        NeuralNetwork(uint32_t inputRows, uint32_t inputColumns, uint32_t outputColumns);
        ~NeuralNetwork();
    public:
        SNN::Matrix Run(const SNN::Matrix& input) const;
        SNN::Matrix Run(const SNN::Matrix& input, const SNN::Matrix& weight, const SNN::Matrix& bias) const;
        float Error(const SNN::Matrix& input, const SNN::Matrix& expectedOutput) const;
        float Error(const SNN::Matrix& input, const SNN::Matrix& weight, const SNN::Matrix& bias, const SNN::Matrix& expectedOutput) const;
        SNN::Parameters Correction(const SNN::Matrix& input, const SNN::Matrix& expectedOutput) const;
        SNN::Parameters Correction(const SNN::Matrix& input, const SNN::Matrix& weight, const SNN::Matrix& bias, const SNN::Matrix& expectedOutput) const;
        void Train(const std::vector<SNN::TrainingPacket>& trainingData);
    private:
        SNN::Matrix m_Weight;
        SNN::Matrix m_Bias;
    };

}

