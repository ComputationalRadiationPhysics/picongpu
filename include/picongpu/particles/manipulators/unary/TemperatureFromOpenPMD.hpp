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

//! @file implements the functor setting a temperature taken from an openPMD file

#if (ENABLE_OPENPMD == 1)

#    pragma once

#    include "picongpu/defines.hpp"
#    include "picongpu/particles/densityProfiles/FromOpenPMDImpl.hpp"
#    include "picongpu/particles/functor/misc/FromOpenPMDMesh.hpp"
#    include "picongpu/particles/manipulators/unary/Temperature.hpp"
#    include "picongpu/particles/manipulators/unary/TemperatureFromOpenPMD.def"

#    include <array>
#    include <cstdint>
#    include <initializer_list>
#    include <sstream>
#    include <stdexcept>
#    include <string>
#    include <utility>

#    include <openPMD/openPMD.hpp>

namespace picongpu::particles::manipulators::unary
{
    namespace detail
    {
        /** Factor converting the values of a temperature mesh to keV
         *
         * See TemperatureFromOpenPMD for the supported units.
         *
         * @param mesh temperature mesh
         * @param description what is loaded, for the log and error messages
         * @throw std::runtime_error if the unitDimension of the mesh is neither temperature, energy nor unset
         */
        HINLINE float_64 temperatureMeshToKeV(::openPMD::Mesh& mesh, std::string const& description)
        {
            // Exact in the SI since 2019
            constexpr float_64 boltzmannConstantSI = 1.380649e-23;

            using Dimension = ::openPMD::UnitDimension;
            auto const unitDimension = mesh.unitDimension();
            auto const unitSI = mesh[::openPMD::RecordComponent::SCALAR].unitSI();
            auto exponents = [](std::initializer_list<std::pair<Dimension, double>> powers)
            {
                auto result = std::array<double, 7>{};
                for(auto const& [dimension, power] : powers)
                    result[static_cast<uint8_t>(dimension)] = power;
                return result;
            };

            float_64 factor = 0.0;
            std::string unit;
            if(unitDimension == exponents({{Dimension::theta, 1.0}}))
            {
                factor = unitSI * sim.si.conv().joule2eV(boltzmannConstantSI) * 1.0e-3;
                unit = "K";
            }
            else if(unitDimension == exponents({{Dimension::L, 2.0}, {Dimension::M, 1.0}, {Dimension::T, -2.0}}))
            {
                factor = unitSI * sim.si.conv().joule2eV(1.0) * 1.0e-3;
                unit = "J";
            }
            else if(unitDimension == exponents({}))
            {
                factor = unitSI;
                unit = "keV (unitDimension not set)";
            }
            else
                throw std::runtime_error(
                    "Loading " + description
                    + ": the unitDimension of the mesh is neither temperature, energy nor unset");

            std::ostringstream message;
            message.precision(10);
            message << "Loading " << description << ": unitSI = " << unitSI << " to " << unit
                    << ", one stored unit = " << factor << " keV";
            log<picLog::PHYSICS>("%1%") % message.str();
            return factor;
        }
    } // namespace detail

    namespace acc
    {
        template<typename T_ParamClass, typename T_ValueFunctor, typename T_SpeciesType>
        struct TemperatureFromOpenPMD : private detail::TemperatureImpl<T_ValueFunctor>
        {
            //! Base implementation class
            using Base = detail::TemperatureImpl<T_ValueFunctor>;

            static constexpr char const* name = "temperatureFromOpenPMD";

            /** Load the temperature of the local domain
             *
             * MPI collective operation: must be called by all ranks.
             *
             * @param currentStep current time iteration
             */
            HINLINE TemperatureFromOpenPMD(uint32_t const currentStep)
                : m_temperatureKeV(
                      particles::functor::misc::FromOpenPMDMesh::selectFilename(
                          T_ParamClass::filename,
                          densityProfiles::RuntimeDensityFile<T_SpeciesType>::get(),
                          speciesName() + "_runtimeDensityFile"),
                      T_ParamClass::datasetName,
                      T_ParamClass::iteration,
                      T_ParamClass::offset,
                      T_ParamClass::defaultTemperature,
                      description(),
                      [](::openPMD::Mesh& mesh) { return unary::detail::temperatureMeshToKeV(mesh, description()); })
            {
            }

            /** Add a thermal momentum with the temperature of the cell
             *
             * @tparam T_StandardNormalRng functor::misc::RngWrapper, standard normal random number generator type
             * @tparam T_Particle particle type
             *
             * @param totalCellOffset total offset including all slides [in cells]
             * @param standardNormalRng standard normal random number generator
             * @param particle particle to be manipulated
             */
            template<typename T_StandardNormalRng, typename T_Particle>
            HDINLINE void operator()(
                DataSpace<simDim> const& totalCellOffset,
                T_StandardNormalRng& standardNormalRng,
                T_Particle& particle)
            {
                float_X const temperatureKeV = math::max(m_temperatureKeV(totalCellOffset), 0.0_X);
                Base::operator()(standardNormalRng, particle, temperatureKeV);
            }

        private:
            HINLINE static std::string speciesName()
            {
                return std::string(T_SpeciesType::FrameType::getName());
            }

            HINLINE static std::string description()
            {
                return "temperature for species \"" + speciesName() + "\"";
            }

            //! Temperature of the local domain [keV]
            PMACC_ALIGN(m_temperatureKeV, particles::functor::misc::FromOpenPMDMesh);
        };
    } // namespace acc
} // namespace picongpu::particles::manipulators::unary

#endif
