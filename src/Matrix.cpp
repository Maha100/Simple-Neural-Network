#include <SNN/Matrix.h>
#include <ostream>
#include <numeric>
#include <cmath>

SNN::Matrix::Matrix() = default;

SNN::Matrix::~Matrix()
{
    delete[] m_Data;
}

SNN::Matrix::Matrix(Matrix&& other)
{
    m_Rows = other.m_Rows;
    m_Columns = other.m_Columns;

    delete[] m_Data;
    m_Data = other.m_Data;

    other.m_Data = nullptr;
}

SNN::Matrix& SNN::Matrix::operator=(Matrix&& other)
{
    m_Rows = other.m_Rows;
    m_Columns = other.m_Columns;

    delete[] m_Data;
    m_Data = other.m_Data;

    other.m_Data = nullptr;

    return *this;
}

SNN::Matrix::Matrix(const Matrix& other)
{
    m_Rows = other.m_Rows;
    m_Columns = other.m_Columns;

    delete[] m_Data;
    m_Data = new float[m_Rows * m_Columns];
    for (uint32_t i = 0; i < m_Rows * m_Columns; i++)
    {
        m_Data[i] = other.m_Data[i];
    }
}

SNN::Matrix& SNN::Matrix::operator=(const Matrix& other)
{
    m_Rows = other.m_Rows;
    m_Columns = other.m_Columns;

    delete[] m_Data;
    m_Data = new float[m_Rows * m_Columns];
    for (uint32_t i = 0; i < m_Rows * m_Columns; i++)
    {
        m_Data[i] = other.m_Data[i];
    }

    return *this;
}

SNN::Matrix SNN::Matrix::operator+(const Matrix& other) const
{
    SNN::Matrix ret = *this;
    for (uint32_t i = 0; i < m_Rows * m_Columns; i++)
        ret[i] += other[i];

    return ret;
}

SNN::Matrix& SNN::Matrix::operator+=(const Matrix& other)
{
    for (uint32_t i = 0; i < m_Rows * m_Columns; i++)
        m_Data[i] += other[i];
    
    return *this;
}

SNN::Matrix SNN::Matrix::operator-(const Matrix& other) const
{
    SNN::Matrix ret = *this;
    for (uint32_t i = 0; i < m_Rows * m_Columns; i++)
        ret[i] -= other[i];

    return ret;
}

SNN::Matrix& SNN::Matrix::operator-=(const Matrix& other)
{
    for (uint32_t i = 0; i < m_Rows * m_Columns; i++)
        m_Data[i] -= other[i];
    
    return *this;
}

SNN::Matrix SNN::Matrix::operator*(float scalar) const
{
    SNN::Matrix ret = *this;
    for (uint32_t i = 0; i < m_Rows * m_Columns; i++)
        ret[i] *= scalar;

    return ret;
}

SNN::Matrix& SNN::Matrix::operator*=(float scalar)
{
    for (uint32_t i = 0; i < m_Rows * m_Columns; i++)
        m_Data[i] *= scalar;
    
    return *this;
}

SNN::Matrix SNN::Matrix::operator*(const Matrix& other) const
{
    SNN::Matrix ret = SNN::Matrix(m_Rows, other.m_Columns);
    for (uint32_t i = 0; i < m_Rows * other.m_Columns; i++)
        ret[i] = 0.0f;
    
    // Source: https://www.geeksforgeeks.org/dsa/strassens-matrix-multiplication/
    for (uint32_t i = 0; i < m_Rows; i++)
    {
        for (uint32_t j = 0; j < other.m_Columns; j++)
        {
            for (uint32_t k = 0; k < m_Columns; k++)
            {
                uint32_t indexIJ = j + i * other.m_Columns;
                uint32_t indexIK = k + i * m_Columns;
                uint32_t indexKJ = j + k * other.m_Columns;

                ret[indexIJ] += m_Data[indexIK] * other[indexKJ];
            }
        }
    }

    return ret;
}

SNN::Matrix& SNN::Matrix::operator*=(const Matrix& other)
{
    SNN::Matrix ret = SNN::Matrix(m_Rows, other.m_Columns);
    for (uint32_t i = 0; i < m_Rows * other.m_Columns; i++)
        ret[i] = 0.0f;
    
    // Source: https://www.geeksforgeeks.org/dsa/strassens-matrix-multiplication/
    for (uint32_t i = 0; i < m_Rows; i++)
    {
        for (uint32_t j = 0; j < other.m_Columns; j++)
        {
            for (uint32_t k = 0; k < m_Columns; k++)
            {
                uint32_t indexIJ = j + i * other.m_Columns;
                uint32_t indexIK = k + i * m_Columns;
                uint32_t indexKJ = j + k * other.m_Columns;

                ret[indexIJ] += m_Data[indexIK] * other[indexKJ];
            }
        }
    }

    *this = SNN::Matrix(std::move(ret));

    return *this;
}

std::ostream& SNN::operator<<(std::ostream& os, const Matrix& obj)
{
    for (uint32_t row = 0; row < obj.m_Rows; row++)
    {
        if (row == 0 || row == obj.m_Rows - 1)
            os << "[";
        else
            os << ' ';

        os << "[ ";
        for (uint32_t column = 0; column < obj.m_Columns; column++)
        {
            uint32_t index = column + row * obj.m_Columns;
            os << obj[index] << ' ';
        }
        os << "]";

        if (row == 0 || row == obj.m_Rows - 1)
            os << "]";
        else
            os << ' ';

        os << '\n';
    }

    return os;
}