/* Copyright 2026 PIConGPU contributors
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

#include "pmacc/Environment.hpp"
#include "pmacc/dimensions/DataSpace.hpp"
#include "pmacc/particles/frame_types.hpp"
#include "pmacc/types.hpp"

namespace pmacc
{
    /** Payload and index-entry counts for one particle send direction.
     *
     * The counts track pushed border frames and per-supercell exchange index entries,
     * respectively. They share a single device allocation and a single host allocation.
     * The value moves between the two copies: a reset (TaskResetExchangeCounters) hands device
     * authority to kernels, a publish (TaskPublishExchangeCounters) copies the device result into
     * the host snapshot.
     *
     * Device side counters are plain memory, so writes must be atomic whenever several threads
     * update the same slot; host mapped memory would serialize those atomics.
     */
    class ExchangeCounters
    {
        static constexpr MemIdxType payloadSlot = 0u;
        static constexpr MemIdxType indexEntriesSlot = 1u;
        static constexpr MemIdxType numCounters = 2u;

    public:
        using DeviceCounters = ::alpaka::Buf<ComputeDevice, vint_t, AlpakaDim<DIM1>, MemIdxType>;
        using HostCounters = decltype(alpaka::allocMappedBufIfSupported<vint_t, MemIdxType>(
            manager::Device<HostDevice>::get().current(),
            manager::Device<ComputeDevice>::get().getPlatform(),
            MemSpace<DIM1>(numCounters).toAlpakaMemVec()));

        ExchangeCounters()
            : deviceCounters(
                  alpaka::allocBuf<vint_t, MemIdxType>(
                      manager::Device<ComputeDevice>::get().current(),
                      MemSpace<DIM1>(numCounters).toAlpakaMemVec()))
            , hostCounters(
                  alpaka::allocMappedBufIfSupported<vint_t, MemIdxType>(
                      manager::Device<HostDevice>::get().current(),
                      manager::Device<ComputeDevice>::get().getPlatform(),
                      MemSpace<DIM1>(numCounters).toAlpakaMemVec()))
        {
        }

        //! Device payload counter; authoritative between reset and publish.
        vint_t* devicePayload()
        {
            return alpaka::getPtrNative(deviceCounters) + payloadSlot;
        }

        //! Device index-entry counter; authoritative between reset and publish.
        vint_t* deviceIndexEntries()
        {
            return alpaka::getPtrNative(deviceCounters) + indexEntriesSlot;
        }

        //! Payload count after the publish task finishes.
        vint_t hostPayload() const
        {
            return alpaka::getPtrNative(hostCounters)[payloadSlot];
        }

        //! Index-entry count after the publish task finishes.
        vint_t hostIndexEntries() const
        {
            return alpaka::getPtrNative(hostCounters)[indexEntriesSlot];
        }

        /** Device allocation, e.g. for the reset fill. */
        DeviceCounters& deviceBuffer()
        {
            return deviceCounters;
        }

        /** Host allocation, e.g. as the destination of the publish copy. */
        HostCounters& hostBuffer()
        {
            return hostCounters;
        }

    private:
        DeviceCounters deviceCounters;
        HostCounters hostCounters;
    };
} // namespace pmacc
