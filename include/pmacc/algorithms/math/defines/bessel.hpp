/* Copyright 2016-2026 Alexander Debus
 *
 * This file is part of PMacc.
 *
 * PMacc is free software: you can redistribute it and/or modify
 * it under the terms of either the GNU General Public License or
 * the GNU Lesser General Public License as published by
 * the Free Software Foundation, either version 3 of the License, or
 * (at your option) any later version.
 *
 * PMacc is distributed in the hope that it will be useful,
 * but WITHOUT ANY WARRANTY; without even the implied warranty of
 * MERCHANTABILITY or FITNESS FOR A PARTICULAR PURPOSE. See the
 * GNU General Public License and the GNU Lesser General Public License
 * for more details.
 *
 * You should have received a copy of the GNU General Public License
 * and the GNU Lesser General Public License along with PMacc.
 * If not, see <http://www.gnu.org/licenses/>.
 */

#pragma once

#include "pmacc/types.hpp"

namespace pmacc
{
    namespace math
    {
        namespace bessel
        {
            /** Modified cylindrical Bessel function of first kind of order 1
             */
            template<typename T_Type>
            struct I1;

            /** Modified cylindrical Bessel function of order 1
             *
             * @param x input value
             * @return float value
             */
            template<typename T_Type>
            HDINLINE typename I1<T_Type>::result i1(T_Type const& x)
            {
                return I1<T_Type>()(x);
            }

            /** Modified cylindrical Bessel function of first kind of order 0.
             */
            template<typename T_Type>
            struct I0;

            /** Modified cylindrical Bessel function of first kind of order 0.
             *
             * @param x input argument
             * @return float value
             */
            template<typename T_Type>
            HDINLINE typename I0<T_Type>::result i0(T_Type const& x)
            {
                return I0<T_Type>()(x);
            }

            /** Bessel function of first kind of order 0
             */
            template<typename T_Type>
            struct J0;

            /** Bessel function of first kind of order 0
             *
             * @param x input argument
             * @return float value
             */
            template<typename T_Type>
            HDINLINE typename J0<T_Type>::result j0(T_Type const& x)
            {
                return J0<T_Type>()(x);
            }

            /** Bessel function of first kind of order 1
             */
            template<typename T_Type>
            struct J1;

            /** Bessel function of first kind of order 1
             *
             * @param x input value
             * @return float value
             */
            template<typename T_Type>
            HDINLINE typename J1<T_Type>::result j1(T_Type const& x)
            {
                return J1<T_Type>()(x);
            }

            /** Exponentially scaled complex Bessel function of the first kind, order zero. */
            template<typename T_Type>
            struct J0e;

            /** Evaluate exp(-abs(Im(z))) * J_0(z) without forming the growing exponential.
             *
             * Available for alpaka::Complex<float> and alpaka::Complex<double> through pmacc/math/Complex.hpp.
             * The scaling is real, preserves conjugation and parity, and equals one on the real axis.
             * Use this interface when the unscaled function would overflow. Nonfinite inputs return NaNs.
             */
            template<typename T_Type>
            HDINLINE typename J0e<T_Type>::result j0e(T_Type const& z)
            {
                return J0e<T_Type>()(z);
            }

            /** Exponentially scaled complex Bessel function of the first kind, order one. */
            template<typename T_Type>
            struct J1e;

            /** Evaluate exp(-abs(Im(z))) * J_1(z) without forming the growing exponential.
             *
             * @see j0e for supported types and scaling conventions.
             */
            template<typename T_Type>
            HDINLINE typename J1e<T_Type>::result j1e(T_Type const& z)
            {
                return J1e<T_Type>()(z);
            }

            /** Bessel function of first kind of order n
             */
            template<typename T_IntType, typename T_FloatType>
            struct Jn;

            /** Bessel function of first kind of order n
             *
             * Calculate the value of the Bessel function
             * of first kind of order n for the input argument.
             *
             * @param n nth order
             * @param x input argument
             * @return float value
             */
            template<typename T_IntType, typename T_FloatType>
            HDINLINE typename Jn<T_IntType, T_FloatType>::result jn(T_IntType const& n, T_FloatType const& x)
            {
                return Jn<T_IntType, T_FloatType>()(n, x);
            }

            /** Bessel function of second kind of order 0
             *
             */
            template<typename T_Type>
            struct Y0;

            /**Bessel function of second kind of order 0
             *
             * @param x input argument
             * @return float value
             */
            template<typename T_Type>
            HDINLINE typename Y0<T_Type>::result y0(T_Type const& x)
            {
                return Y0<T_Type>()(x);
            }

            /* Bessel function of second kind of order 1.
             */
            template<typename T_Type>
            struct Y1;

            /** Bessel function of second kind of order 1
             *
             * @param x input argument
             * @return float value
             */
            template<typename T_Type>
            HDINLINE typename Y1<T_Type>::result y1(T_Type const& x)
            {
                return Y1<T_Type>()(x);
            }

            /** Bessel function of second kind of order n.
             */
            template<typename T_IntType, typename T_FloatType>
            struct Yn;

            /** Bessel function of second kind of order n
             *
             * Calculate the value of the Bessel function
             * of second kind of order n for the input argument.
             *
             * @param n nth order
             * @param x input argument
             * @return float value
             */
            template<typename T_IntType, typename T_FloatType>
            HDINLINE typename Yn<T_IntType, T_FloatType>::result yn(T_IntType const& n, T_FloatType const& x)
            {
                return Yn<T_IntType, T_FloatType>()(n, x);
            }

        } // namespace bessel
    } // namespace math
} // namespace pmacc

#include "pmacc/algorithms/math/doubleMath/bessel.tpp"
#include "pmacc/algorithms/math/floatMath/bessel.tpp"
