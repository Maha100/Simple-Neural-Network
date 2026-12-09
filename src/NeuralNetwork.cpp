#include <iostream>
#include <vector>
#include <cmath>
#include <SNN/Matrix.h>
#include <SNN/NeuralNetwork.h>

SNN::NeuralNetwork::NeuralNetwork() = default;

SNN::NeuralNetwork::NeuralNetwork(uint32_t inputRows, uint32_t inputColumns, uint32_t outputColumns) :
    m_Weight(SNN::Matrix(inputColumns, outputColumns, 0.0f)), m_Bias(SNN::Matrix(inputRows, outputColumns, 0.0f)) {}

SNN::NeuralNetwork::~NeuralNetwork() = default;

SNN::Matrix SNN::NeuralNetwork::Run(const SNN::Matrix& input) const
{
    SNN::Matrix output = input * m_Weight + m_Bias;

    output[0] = (1.0f / (std::expf(-output[0]) + 1.0f));

    return output;
}

SNN::Matrix SNN::NeuralNetwork::Run(const SNN::Matrix& input, const SNN::Matrix& weight, const SNN::Matrix& bias) const
{
    SNN::Matrix output = input * weight + bias;

    output[0] = (1.0f / (std::expf(-output[0]) + 1.0f));

    return output;
}

float SNN::NeuralNetwork::Error(const SNN::Matrix& input, const SNN::Matrix& expectedOutput) const
{
    SNN::Matrix error = Run(input) - expectedOutput;

    return error.LengthSquared();
}

float SNN::NeuralNetwork::Error(const SNN::Matrix& input, const SNN::Matrix& weight, const SNN::Matrix& bias, const SNN::Matrix& expectedOutput) const
{
    SNN::Matrix error = Run(input, weight, bias) - expectedOutput;

    return error.LengthSquared();
}

SNN::Parameters SNN::NeuralNetwork::Correction(const SNN::Matrix& input, const SNN::Matrix& expectedOutput) const
{
    constexpr float invDelta = 100.0f;
    constexpr float delta = 1.0f / invDelta;

    float initialError = Error(input, expectedOutput);

    SNN::Matrix weightCorrection = SNN::Matrix(m_Weight.Rows(), m_Weight.Columns());
    for (uint32_t i = 0; i < m_Weight.Rows() * m_Weight.Columns(); i++)
    {
        SNN::Matrix weightPrime = m_Weight;
        weightPrime[i] += delta;

        weightCorrection[i] = -invDelta * (Error(input, weightPrime, m_Bias, expectedOutput) - initialError);
    }

    SNN::Matrix biasCorrection = SNN::Matrix(m_Bias.Rows(), m_Bias.Columns());
    for (uint32_t i = 0; i < m_Bias.Rows() * m_Bias.Columns(); i++)
    {
        SNN::Matrix biasPrime = m_Bias;
        biasPrime[i] += delta;

        biasCorrection[i] = -invDelta * (Error(input, m_Weight, biasPrime, expectedOutput) - initialError);
    }

    SNN::Parameters p;
    p.Weight = std::move(weightCorrection);
    p.Bias = std::move(biasCorrection);

    return p;
}

SNN::Parameters SNN::NeuralNetwork::Correction(const SNN::Matrix& input, const SNN::Matrix& weight, const SNN::Matrix& bias, const SNN::Matrix& expectedOutput) const
{
    constexpr float invDelta = 100.0f;
    constexpr float delta = 1.0f / invDelta;

    float initialError = Error(input, weight, bias, expectedOutput);

    SNN::Matrix weightCorrection = SNN::Matrix(weight.Rows(), weight.Columns());
    for (uint32_t i = 0; i < weight.Rows() * weight.Columns(); i++)
    {
        SNN::Matrix weightPrime = weight;
        weightPrime[i] += delta;

        weightCorrection[i] = -invDelta * (Error(input, weightPrime, bias, expectedOutput) - initialError);
    }

    SNN::Matrix biasCorrection = SNN::Matrix(bias.Rows(), bias.Columns());
    for (uint32_t i = 0; i < bias.Rows() * bias.Columns(); i++)
    {
        SNN::Matrix biasPrime = bias;
        biasPrime[i] += delta;

        biasCorrection[i] = -invDelta * (Error(input, weight, biasPrime, expectedOutput) - initialError);
    }

    SNN::Parameters p;
    p.Weight = std::move(weightCorrection);
    p.Bias = std::move(biasCorrection);

    return p;
}

void SNN::NeuralNetwork::Train(const std::vector<SNN::TrainingPacket>& trainingData)
{
    constexpr uint32_t iter = 100;
    constexpr float alpha = 0.01f;

    for (uint32_t i = 0; i < iter; i++)
    {
        for (const SNN::TrainingPacket& tp : trainingData)
        {
            for (uint32_t j = 0; j < iter; j++)
            {
                SNN::Parameters p = Correction(tp.Input, tp.Output);
                m_Weight += p.Weight * alpha;
                m_Bias += p.Bias * alpha;
            }
        }
    }
}

