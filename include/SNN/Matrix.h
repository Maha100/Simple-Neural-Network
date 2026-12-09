#pragma once

#include <ostream>
#include <cstdint>
#include <cmath>

namespace SNN
{

    class Matrix
    {
    public:
        Matrix();
        ~Matrix();

        Matrix(Matrix&& other);
        Matrix& operator=(Matrix&& other);

        Matrix(const Matrix& other);
        Matrix& operator=(const Matrix& other);

        template<typename... Args> 
        Matrix(uint32_t rows, uint32_t columns, Args... args)
        {
            m_Rows = rows;
            m_Columns = columns;

            delete[] m_Data;
            m_Data = new float[m_Rows * m_Columns]{ static_cast<float>(args)... };
        }
    public:
        inline uint32_t Rows() const
        {
            return m_Rows;
        }

        inline uint32_t Columns() const
        {
            return m_Columns;
        }
        
        inline float Length() const
        {
            float sum = 0.0f;
            for (uint32_t i = 0; i < m_Columns * m_Rows; i++)
                sum += m_Data[i] * m_Data[i];

            return std::sqrtf(sum);
        }

        inline float LengthSquared() const
        {
            float sum = 0.0f;
            for (uint32_t i = 0; i < m_Columns * m_Rows; i++)
                sum += m_Data[i] * m_Data[i];

            return sum;
        }
    public:
        inline float operator[](uint32_t index) const
        {
            return m_Data[index];
        }

        inline float& operator[](uint32_t index)
        {
            return m_Data[index];
        }
        
        // Matrix dimensions must be equal.
        Matrix operator+(const Matrix& other) const;
        // Matrix dimensions must be equal.
        Matrix& operator+=(const Matrix& other);

        // Matrix dimensions must be equal.
        Matrix operator-(const Matrix& other) const;
        // Matrix dimensions must be equal.
        Matrix& operator-=(const Matrix& other);

        Matrix operator*(float scalar) const;
        Matrix& operator*=(float scalar);

        // The number of columns in the first matrix must match the number of rows in the second matrix.
        Matrix operator*(const Matrix& other) const;
        // The number of columns in the first matrix must match the number of rows in the second matrix.
        Matrix& operator*=(const Matrix& other);

        friend std::ostream& operator<<(std::ostream& os, const Matrix& obj);
    private:
        float* m_Data = nullptr;
        uint32_t m_Rows = 0, m_Columns = 0;
    };

}
