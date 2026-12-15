/* Copyright 2013-2024 Heiko Burau, Rene Widera, Benjamin Worpitz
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

#include "pmacc/algorithms/math.hpp"
#include "pmacc/math/operation/traits.hpp"
#include "pmacc/mpi/GetMPI_Op.hpp"
#include "pmacc/types.hpp"

#include <limits>

namespace pmacc
{
    namespace math
    {
        namespace operation
        {
            struct Min
            {
                template<typename Dst, typename Src>
                HDINLINE constexpr void operator()(Dst& dst, Src const& src) const
                {
                    dst = pmacc::math::min(dst, src);
                }

                template<typename Dst, typename Src, typename T_Worker>
                HDINLINE constexpr void operator()(T_Worker const& worker, Dst& dst, Src const& src) const
                {
                    dst = alpaka::math::min(worker.getAcc(), dst, src);
                }
            };

            namespace traits
            {
                template<>
                struct AlpakaAtomicOp<Min>
                {
                    using type = alpaka::AtomicMin;
                };

                /**
                 * @brief The neutral element for Min is positive infinity if available, or the highest finite value.
                 * @tparam T_Value The value type for which to get the neutral element.
                 */
                template<typename T_Value>
                struct NeutralElement<Min, T_Value>
                {
                    static constexpr T_Value value = []
                    {
                        using Limits = std::numeric_limits<T_Value>;
                        if constexpr(Limits::has_infinity)
                            return Limits::infinity();
                        else
                            return Limits::max();
                    }();
                };

            } // namespace traits

        } // namespace operation
    } // namespace math
} // namespace pmacc

namespace pmacc
{
    namespace mpi
    {
        template<>
        HINLINE MPI_Op getMPI_Op<pmacc::math::operation::Min>()
        {
            return MPI_MIN;
        }
    } // namespace mpi
} // namespace pmacc
