/* Copyright 2026 Arthur Hirsch-Passicos
 *
 * This file is part of PIConGPU.
 *
 * PIConGPU is free software: you can redistribute it and/or modify
 * it under the terms of the GNU General Public License as published by
 * the Free Software Foundation, either version 3 of the License, or
 * (at your option) any later version.
 *
 * PIConGPU is distributed in the hope that it will be useful,
 * but WITHOUT ANY WARRANTY; without even the implied warranty of
 * MERCHANTABILITY or FITNESS FOR A PARTICULAR PURPOSE. See the
 * GNU General Public License for more details.
 *
 * You should have received a copy of the GNU General Public License
 * along with PIConGPU.
 * If not, see <http://www.gnu.org/licenses/>.
 */

//! @file implements the functor setting the charge state of macro-ions from an openPMD file

#if (ENABLE_OPENPMD == 1)

#    pragma once

#    include "picongpu/defines.hpp"
#    include "picongpu/particles/densityProfiles/FromOpenPMDImpl.hpp"
#    include "picongpu/particles/functor/misc/FromOpenPMDMesh.hpp"
#    include "picongpu/particles/manipulators/unary/ChargeStateFromOpenPMD.def"
#    include "picongpu/particles/traits/GetAtomicNumbers.hpp"

// safe to import in .param files since does not import a .param itself
#    include "picongpu/particles/atomicPhysics/SetChargeState.hpp"

#    include <array>
#    include <cstdint>
#    include <sstream>
#    include <stdexcept>
#    include <string>

#    include <openPMD/openPMD.hpp>

namespace picongpu::particles::manipulators::unary
{
    namespace detail
    {
        /** Factor converting the values of a charge state mesh to a number of elementary charges
         *
         * @param mesh charge state mesh
         * @param description what is loaded, for the log and error messages
         * @throw std::runtime_error if the mesh is not dimensionless
         */
        HINLINE float_64 chargeStateMeshFactor(::openPMD::Mesh& mesh, std::string const& description)
        {
            if(mesh.unitDimension() != std::array<double, 7>{})
                throw std::runtime_error(
                    "Loading " + description + ": the mesh must be dimensionless (unitDimension all zero)");
            auto const unitSI = mesh[::openPMD::RecordComponent::SCALAR].unitSI();
            if(unitSI != 1.0)
            {
                std::ostringstream message;
                message.precision(10);
                message << "Loading " << description << ": values are multiplied by unitSI = " << unitSI;
                log<picLog::PHYSICS>("%1%") % message.str();
            }
            return unitSI;
        }
    } // namespace detail

    namespace acc
    {
        template<typename T_ParamClass, typename T_SpeciesType>
        struct ChargeStateFromOpenPMD
        {
            static constexpr char const* name = "chargeStateFromOpenPMD";

            /** Load the mean charge state of the local domain
             *
             * MPI collective operation: must be called by all ranks.
             *
             * @param currentStep current time iteration
             */
            HINLINE ChargeStateFromOpenPMD(uint32_t const currentStep)
                : m_meanChargeState(
                      particles::functor::misc::FromOpenPMDMesh::selectFilename(
                          T_ParamClass::filename,
                          densityProfiles::RuntimeDensityFile<T_SpeciesType>::get(),
                          speciesName() + "_runtimeDensityFile"),
                      T_ParamClass::datasetName,
                      T_ParamClass::iteration,
                      T_ParamClass::offset,
                      T_ParamClass::defaultChargeState,
                      description(),
                      [](::openPMD::Mesh& mesh) { return unary::detail::chargeStateMeshFactor(mesh, description()); })
            {
            }

            /** Set the charge state of the macro-ion
             *
             * @tparam T_UniformRng functor::misc::RngWrapper, uniform random number generator in [0, 1)
             * @tparam T_Ion macro-ion type
             *
             * @param totalCellOffset total offset including all slides [in cells]
             * @param uniformRng uniform random number generator
             * @param ion macro-ion to be manipulated
             */
            template<typename T_UniformRng, typename T_Ion>
            HDINLINE void operator()(DataSpace<simDim> const& totalCellOffset, T_UniformRng& uniformRng, T_Ion& ion)
            {
                constexpr float_X protonNumber = picongpu::traits::GetAtomicNumbers<T_Ion>::type::numberOfProtons;

                float_X const meanChargeState
                    = math::min(math::max(m_meanChargeState(totalCellOffset), 0.0_X), protonNumber);
                float_X const lowerChargeState = math::floor(meanChargeState);
                // upper neighbour with probability (mean - lower): the expectation value is the mean
                float_X const chargeState = (uniformRng() < meanChargeState - lowerChargeState)
                                                ? lowerChargeState + 1.0_X
                                                : lowerChargeState;

                picongpu::particles::atomicPhysics::SetChargeState{}(ion, protonNumber - chargeState);
            }

        private:
            HINLINE static std::string speciesName()
            {
                return std::string(T_SpeciesType::FrameType::getName());
            }

            HINLINE static std::string description()
            {
                return "mean charge state for species \"" + speciesName() + "\"";
            }

            //! Mean charge state of the local domain
            PMACC_ALIGN(m_meanChargeState, particles::functor::misc::FromOpenPMDMesh);
        };
    } // namespace acc
} // namespace picongpu::particles::manipulators::unary

#endif
