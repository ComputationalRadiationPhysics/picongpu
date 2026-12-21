/* Copyright 2025-2026 Tapish Narwal, Luca Pennati, Rene Widera, Edgar Marquardt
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

#include "picongpu/simulation/stage/Poisson.hpp"

#include "picongpu/defines.hpp"
#include "picongpu/fields/FieldJ.hpp"
#include "picongpu/fields/FieldJ.kernel"
#include "picongpu/fields/FieldTmpOperations.hpp"
#include "picongpu/fields/currentDeposition/Deposit.hpp"
#include "picongpu/fields/poissonSolver/BoundaryConditions.hpp"
#include "picongpu/fields/poissonSolver/Stencil.hpp"
#include "picongpu/param/poissonSolver.param"
#include "picongpu/particles/filter/filter.hpp"
#include "picongpu/particles/param.hpp"
#include "picongpu/particles/particleToGrid/CombinedDerive.hpp"
#include "picongpu/particles/particleToGrid/ComputeGridValuePerFrame.hpp"

#include <pmacc/Environment.hpp>
#include <pmacc/algorithms/ForEachCell.hpp>
#include <pmacc/dataManagement/DataConnector.hpp>
#include <pmacc/math/functions/Abs.hpp>
#include <pmacc/memory/boxes/DataBoxDim1Access.hpp>
#include <pmacc/memory/boxes/DataBoxUnaryTransform.hpp>
#include <pmacc/particles/traits/FilterByFlag.hpp>
#include <pmacc/type/Area.hpp>

#include <chrono>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <sstream>
#include <string>
#include <tuple>

#include <picongpu/param/particle.param>

namespace picongpu
{
    namespace simulation
    {
        namespace stage
        {
            namespace detail
            {

                template<typename T_SpeciesType, typename T_Area>
                struct ComputeChargeDensity
                {
                    using SpeciesType = pmacc::particles::meta::FindByNameOrType_t<VectorAllSpecies, T_SpeciesType>;
                    static uint32_t const area = T_Area::value;

                    HINLINE void operator()(FieldTmp& fieldTmp, uint32_t const currentStep) const
                    {
                        DataConnector& dc = Environment<>::get().DataConnector();

                        /* load species without copying the particle data to the host */
                        auto speciesTmp = dc.get<SpeciesType>(SpeciesType::FrameType::getName());

                        /* run algorithm */
                        using ChargeDensitySolver = typename particles::particleToGrid::CreateFieldTmpOperation_t<
                            SpeciesType,
                            particles::particleToGrid::derivedAttributes::ChargeDensity>::Solver;

                        computeFieldTmpValue<area, ChargeDensitySolver>(fieldTmp, *speciesTmp, currentStep);
                    }
                };

            } // namespace detail

            namespace deriveField = particles::particleToGrid;
            template<typename T>
            using SpeciesEligibleForChargeConservation = typename particles::traits::
                SpeciesEligibleForSolver<T, deriveField::derivedAttributes::ChargeDensity>::type;

            Poisson::Poisson() : localReduce{std::make_unique<pmacc::device::Reduce>(1024)}
            {
            }

            void Poisson::init(MappingDesc const mappingDesc)
            {
                m_mappingDesc = std::make_optional<MappingDesc>(mappingDesc);

                if(m_useSolver)
                {
                    /* Fail early with an actionable message instead of letting a
                     * huge grid die later during an allocation deep in the particle
                     * setup. The solver keeps eleven grid-sized float_64 buffers:
                     * seven Krylov vectors (pk, rk, r0, mpk, ampk, zk, azk), three
                     * preconditioner scratch buffers (y, w, z) and FieldV. Each
                     * buffer is allocated on host and device, so the estimate is
                     * 11 * cells * 2 * sizeof(float_64) = 176 B/cell. Exchange
                     * buffers and shared-memory (APU) layouts are not modelled;
                     * this is a cheap early guard, not an exact allocator.
                     */
                    constexpr std::size_t numWorkBuffers = 11u;
                    auto const gridSize = m_mappingDesc->getGridLayout().sizeND();
                    std::size_t const cellsPerRank = static_cast<std::size_t>(gridSize.productOfComponents());
                    std::size_t const requiredDeviceBytes = numWorkBuffers * cellsPerRank * sizeof(float_64);
                    std::size_t const requiredHostBytes = requiredDeviceBytes;

                    std::size_t freeDeviceBytes = 0u;
                    Environment<>::get().MemoryInfo().getMemoryInfo(&freeDeviceBytes);

                    // A reported free memory of zero means the backend does not
                    // expose the value; skip the guard instead of failing falsely.
                    if(freeDeviceBytes > 0u && requiredDeviceBytes > freeDeviceBytes)
                    {
                        std::ostringstream errorMessage;
                        errorMessage << "Poisson solver cannot allocate its float_64 work buffers: requires "
                                     << (requiredDeviceBytes + requiredHostBytes) << " bytes in total ("
                                     << requiredDeviceBytes << " bytes on the device and " << requiredHostBytes
                                     << " bytes on the host) for " << numWorkBuffers << " grid-sized buffers over "
                                     << cellsPerRank << " cells per rank, but only " << freeDeviceBytes
                                     << " bytes of device memory are available per rank. Reduce the simulation grid "
                                        "size (--grid) or increase the number of devices (-d) to lower the per-device "
                                        "memory footprint.";
                        throw std::runtime_error(errorMessage.str());
                    }

                    pkBuffer = std::make_unique<GridBuffer<float_64, simDim>>(m_mappingDesc->getGridLayout());
                    rkBuffer = std::make_unique<GridBuffer<float_64, simDim>>(m_mappingDesc->getGridLayout());
                    r0Buffer = std::make_unique<GridBuffer<float_64, simDim>>(m_mappingDesc->getGridLayout());
                    mpkBuffer = std::make_unique<GridBuffer<float_64, simDim>>(m_mappingDesc->getGridLayout());
                    ampkBuffer = std::make_unique<GridBuffer<float_64, simDim>>(m_mappingDesc->getGridLayout());
                    zkBuffer = std::make_unique<GridBuffer<float_64, simDim>>(m_mappingDesc->getGridLayout());
                    azkBuffer = std::make_unique<GridBuffer<float_64, simDim>>(m_mappingDesc->getGridLayout());
                    fieldV = std::make_shared<fields::poissonSolver::FieldV>(m_mappingDesc.value());
                    fieldV->fieldVBuffer->getDeviceBuffer().setValue(0.0);

                    yBuffer = std::make_unique<GridBuffer<float_64, simDim>>(m_mappingDesc->getGridLayout());
                    wBuffer = std::make_unique<GridBuffer<float_64, simDim>>(m_mappingDesc->getGridLayout());
                    zBuffer = std::make_unique<GridBuffer<float_64, simDim>>(m_mappingDesc->getGridLayout());

                    auto const commTag0 = pmacc::traits::getUniqueId<uint32_t>();
                    auto const commTag1 = pmacc::traits::getUniqueId<uint32_t>();
                    auto const commTagPk = pmacc::traits::getUniqueId<uint32_t>();
                    auto const commTagRk = pmacc::traits::getUniqueId<uint32_t>();
                    auto const commTagFieldV = pmacc::traits::getUniqueId<uint32_t>();

                    auto const commTagY = pmacc::traits::getUniqueId<uint32_t>();
                    /*go over all directions*/
                    for(uint32_t i = 1; i < NumberOfExchanges<simDim>::value; ++i)
                    {
                        // set communication only for planes
                        if(FRONT % i == 0)
                        {
                            DataSpace<simDim> relativeMask = Mask::getRelativeDirections<simDim>(i);
                            /* guarding cells depend on direction
                             * for negative direction use originGuard else endGuard (relative direction ZERO is
                             * ignored) don't switch end and origin because this is a read buffer and no send buffer
                             */
                            auto guardingCells = DataSpace<simDim>::create(0);
                            for(uint32_t d = 0; d < simDim; ++d)
                                guardingCells[d] = (relativeMask[d] == 0 ? 0 : 1);
                            mpkBuffer->addExchange(GUARD, i, guardingCells, commTag0);
                            zkBuffer->addExchange(GUARD, i, guardingCells, commTag1);
                            pkBuffer->addExchange(GUARD, i, guardingCells, commTagPk);
                            rkBuffer->addExchange(GUARD, i, guardingCells, commTagRk);
                            fieldV->fieldVBuffer->addExchange(GUARD, i, guardingCells, commTagFieldV);

                            yBuffer->addExchange(GUARD, i, guardingCells, commTagY);
                        }
                    }
                    DataConnector& dc = Environment<>::get().DataConnector();
                    dc.share(fieldV);

                    participate(true);
                }
            }

            template<typename T_TranformFunctor>
            class TransformDataBox : private T_TranformFunctor
            {
            public:
                using ValueType = decltype(std::declval<T_TranformFunctor>()(DataSpace<simDim>::create(0)));

                static constexpr std::uint32_t Dim = simDim;

                HDINLINE TransformDataBox() = default;

                HDINLINE TransformDataBox(T_TranformFunctor transformFunc) : T_TranformFunctor(transformFunc)
                {
                }

                HDINLINE TransformDataBox(TransformDataBox const&) = default;

                HDINLINE ValueType operator()(DataSpace<simDim> const& idx) const
                {
                    return T_TranformFunctor::operator()(idx + m_offset);
                }

                HDINLINE ValueType operator[](DataSpace<simDim> const idx) const
                {
                    return T_TranformFunctor::operator()(idx + m_offset);
                }

                HDINLINE TransformDataBox shift(DataSpace<simDim> const& offset) const
                {
                    TransformDataBox result(*this);
                    result.m_offset += offset;
                    return result;
                }

                DataSpace<simDim> m_offset = DataSpace<simDim>::create(0);
            };

            template<typename T_TranformFunctor>
            inline auto Poisson::reduceGlobal(
                DataSpace<simDim> fieldSize,
                auto dataBoxIn,
                T_TranformFunctor reduceFunctor)
            {
                DataBoxDim1Access<decltype(dataBoxIn)> d1Access(dataBoxIn, fieldSize);

                float_64 resultLocal = (*localReduce)(reduceFunctor, d1Access, fieldSize.productOfComponents());

                // avoid deadlock between not finished pmacc tasks and mpi blocking collectives
                eventSystem::getTransactionEvent().waitForFinished();
                float_64 resultGlobal;
                mpiReduce(reduceFunctor, &resultGlobal, &resultLocal, 1, mpi::reduceMethods::AllReduce());

                return resultGlobal;
            }

            void Poisson::preconditioner(
                std::unique_ptr<GridBuffer<float_64, simDim>>& xBuffer,
                std::unique_ptr<GridBuffer<float_64, simDim>>& bBuffer)
            {
                yBuffer->getDeviceBuffer().setValue(0.0);
                wBuffer->getDeviceBuffer().setValue(0.0);
                zBuffer->getDeviceBuffer().setValue(0.0);

                namespace poi = fields::poissonSolver;
                auto boundaryConditions = poi::BoundaryConditions{};

                SubGrid<simDim> const& subGrid = Environment<simDim>::get().SubGrid();
                auto [eigenMin, eigenMax]
                    = boundaryConditions.eigenBounds(subGrid.getGlobalDomain().size, sim.pic.getCellSize<float_64>());

                float_64 const theta = 0.5 * (eigenMax + eigenMin);
                float_64 const delta = 0.5 * (eigenMax - eigenMin);
                float_64 const sigma = theta / delta;
                // precalculate inverse values to avoid division in the kernel
                float_64 const invtheta = 1.0 / theta;
                float_64 const invdelta = 1.0 / delta;
                float_64 const invsigma = 1.0 / sigma;

                bBuffer->communication();
                // Use boundary conditions as defined in BoundaryConditions.hpp.
                boundaryConditions(*bBuffer, m_mappingDesc.value());

                auto coreBorderMapper = makeAreaMapper<CORE + BORDER>(m_mappingDesc.value());

                // Step i = 0: initial approximation
                pmacc::algorithms::forEachCell(
                    coreBorderMapper,
                    [invtheta] DEVICEONLY(auto, auto const bValue) -> float_64 { return bValue * invtheta; },
                    zBuffer->getDeviceBuffer(),
                    bBuffer->getDeviceBuffer());
                zBuffer->communication();
                boundaryConditions(*zBuffer, m_mappingDesc.value());

                if(m_maxPreconditionerSteps <= 1)
                {
                    xBuffer->getDeviceBuffer().copyFrom(zBuffer->getDeviceBuffer());
                    return;
                }

                // Step i = 1: first iteration
                poi::stencil(
                    coreBorderMapper,
                    poi::StencilFunc{},
                    yBuffer->getDeviceBuffer(),
                    bBuffer->getDeviceBuffer());
                yBuffer->communication();
                boundaryConditions(*yBuffer, m_mappingDesc.value());

                float_64 rhoOld = invsigma;
                float_64 rhoCurrent = 1. / (2. * sigma - rhoOld);

                pmacc::algorithms::forEachCell(
                    coreBorderMapper,
                    [rhoCurrent, invtheta, invdelta] DEVICEONLY(auto const yValue) -> float_64
                    { return -2.0 * rhoCurrent * yValue * invtheta * invdelta; },
                    yBuffer->getDeviceBuffer());
                yBuffer->communication();
                boundaryConditions(*yBuffer, m_mappingDesc.value());

                pmacc::algorithms::forEachCell(
                    coreBorderMapper,
                    [rhoCurrent, invdelta] DEVICEONLY(auto const yValue, auto const bValue) -> float_64
                    { return yValue + 4.0 * bValue * rhoCurrent * invdelta; },
                    yBuffer->getDeviceBuffer(),
                    bBuffer->getDeviceBuffer());
                yBuffer->communication();
                boundaryConditions(*yBuffer, m_mappingDesc.value());

                if(m_maxPreconditionerSteps <= 2)
                {
                    xBuffer->getDeviceBuffer().copyFrom(yBuffer->getDeviceBuffer());
                    return;
                }

                // Step i >= 2: subsequent iterations
                uint32_t iterMax = m_maxPreconditionerSteps;
                for(uint32_t i = 2; i < iterMax; ++i)
                {
                    rhoOld = rhoCurrent;
                    rhoCurrent = 1. / (2. * sigma - rhoOld);
                    yBuffer->communication();

                    poi::stencil(
                        coreBorderMapper,
                        poi::StencilFunc{},
                        wBuffer->getDeviceBuffer(),
                        yBuffer->getDeviceBuffer());
                    boundaryConditions(*wBuffer, m_mappingDesc.value());

                    pmacc::algorithms::forEachCell(
                        coreBorderMapper,
                        [rhoCurrent, invdelta] DEVICEONLY(auto const wValue) -> float_64
                        { return -2.0 * rhoCurrent * wValue * invdelta; },
                        wBuffer->getDeviceBuffer());
                    boundaryConditions(*wBuffer, m_mappingDesc.value());

                    pmacc::algorithms::forEachCell(
                        coreBorderMapper,
                        [rhoCurrent, invdelta] DEVICEONLY(auto const wValue, auto const bValue) -> float_64
                        { return wValue + 2.0 * rhoCurrent * bValue * invdelta; },
                        wBuffer->getDeviceBuffer(),
                        bBuffer->getDeviceBuffer());
                    boundaryConditions(*wBuffer, m_mappingDesc.value());

                    pmacc::algorithms::forEachCell(
                        coreBorderMapper,
                        [rhoCurrent, sigma] DEVICEONLY(auto const wValue, auto const yValue) -> float_64
                        { return wValue + 2.0 * rhoCurrent * sigma * yValue; },
                        wBuffer->getDeviceBuffer(),
                        yBuffer->getDeviceBuffer());
                    boundaryConditions(*wBuffer, m_mappingDesc.value());

                    pmacc::algorithms::forEachCell(
                        coreBorderMapper,
                        [rhoCurrent, rhoOld] DEVICEONLY(auto const wValue, auto const zValue) -> float_64
                        { return wValue - rhoCurrent * rhoOld * zValue; },
                        wBuffer->getDeviceBuffer(),
                        zBuffer->getDeviceBuffer());
                    boundaryConditions(*wBuffer, m_mappingDesc.value());

                    zBuffer->getDeviceBuffer().copyFrom(yBuffer->getDeviceBuffer());
                    yBuffer->getDeviceBuffer().copyFrom(wBuffer->getDeviceBuffer());
                } // loop
                xBuffer->getDeviceBuffer().copyFrom(wBuffer->getDeviceBuffer());
                return;
            }

            void Poisson::operator()(uint32_t const currentStep)
            {
                namespace poi = fields::poissonSolver;

                // only one rank is writing status initial information of the poisson solver
                bool mainRank = pmacc::Environment<simDim>::get().GridController().getGlobalRank() == 0;
                if(mainRank)
                    log<picLog::PHYSICS>("Poisson solver:");
                if(!m_useSolver)
                {
                    if(mainRank)
                        log<picLog::PHYSICS>("  - disabled");
                    return;
                }

                pmacc::eventSystem::getTransactionEvent().waitForFinished();
                auto beginT = std::chrono::high_resolution_clock::now();

                constexpr uint fieldRhoSlot = 0;
                pmacc::DataConnector& dc = pmacc::Environment<>::get().DataConnector();
                auto& fieldRho = *dc.get<FieldTmp>(FieldTmp::getUniqueId(fieldRhoSlot));

                pmacc::DataSpace<simDim> numGuardCells = fieldRho.getGridLayout().guardSizeND();
                pmacc::DataSpace<simDim> coreBorderSize = fieldRho.getGridLayout().sizeWithoutGuardND();

                using EligibleSpecies = pmacc::mp_filter<SpeciesEligibleForChargeConservation, VectorAllSpecies>;
                /* calculate and add the charge density values from all species in FieldTmp */
                pmacc::meta::ForEach<
                    EligibleSpecies,
                    detail::ComputeChargeDensity<boost::mpl::_1, pmacc::mp_int<CORE + BORDER>>,
                    boost::mpl::_1>
                    computeChargeDensity;

                fieldRho.getGridBuffer().getDeviceBuffer().setValue(FieldTmp::ValueType(0.0));
                computeChargeDensity(fieldRho, currentStep);

                /* add results of all species that are still in GUARD to next GPUs BORDER */
                pmacc::EventTask fieldTmpEvent
                    = fieldRho.asyncCommunication(pmacc::eventSystem::getTransactionEvent());
                pmacc::eventSystem::setTransactionEvent(fieldTmpEvent);

                // Use boundary conditions as defined in poissonSolver.param (and BoundaryConditions.hpp).
                auto boundaryConditions = poi::BoundaryConditions{};
                if(mainRank)
                    log<picLog::PHYSICS>("  - used boundary conditions: %1%") % boundaryConditions.name;
                boundaryConditions(*fieldV.get(), m_mappingDesc.value());

                /* make mappers*/
                auto coreBorderMapper = pmacc::makeAreaMapper<CORE + BORDER>(m_mappingDesc.value());
                auto allMapper = pmacc::makeAreaMapper<CORE + BORDER + GUARD>(m_mappingDesc.value());

                TransformDataBox ones([] DEVICEONLY(pmacc::DataSpace<simDim> const&) -> float_64 { return 1.0; });
                float_64 const globalCellCount = reduceGlobal(coreBorderSize, ones);

                if(boundaryConditions.needsSpecificMeans())
                {
                    // Some boundary conditions require the mean of rho to be a specific value.
                    // For example, Dirichlet BCs require rho to have mean zero only in fully periodic
                    // conditions, while Neumann BCs require rho to have a specific mean.
                    // This section calculates the current mean of rho and adjusts it to meet the required mean.
                    // This should leave the resulting E-field intact, even if the potetial is shifted.
                    auto rhoBox = fieldRho.getDeviceDataBox().shift(numGuardCells);

                    TransformDataBox rhoValues(
                        [rhoBox] DEVICEONLY(pmacc::DataSpace<simDim> const& idx) -> float_64
                        { return precisionCast<float_64>(rhoBox[idx].x()); });

                    float_64 const globalRhoSum = reduceGlobal(coreBorderSize, rhoValues);
                    float_64 const meanRho = globalRhoSum / globalCellCount;

                    /* Peak absolute source value before the projection. The warning
                     * below reports the removed offset relative to this scale.
                     */
                    TransformDataBox rhoAbsValues(
                        [rhoBox] DEVICEONLY(pmacc::DataSpace<simDim> const& idx) -> float_64
                        { return pmacc::math::abs(precisionCast<float_64>(rhoBox[idx].x())); });
                    float_64 const maxAbsRho
                        = reduceGlobal(coreBorderSize, rhoAbsValues, pmacc::math::operation::Max());


                    auto const globalDomainSize = Environment<simDim>::get().SubGrid().getGlobalDomain().size;
                    auto const cellSize = sim.pic.getCellSize<float_64>();
                    float_64 const targetMeanRho = boundaryConditions.specificRhoMean(globalDomainSize, cellSize);
                    float_64 const meanRhoCorr = meanRho - targetMeanRho;
                    float_64 const meanRhoCorrRel = maxAbsRho > 0.0 ? pmacc::math::abs(meanRhoCorr) / maxAbsRho : 0.0;

                    if(mainRank)
                    {
                        log<picLog::PHYSICS>(
                            "  - offsetting mean of rho by: %1% to reach target mean: %2%. "
                            "Relative offset (to max |rho|): %3%, as required by requested combination"
                            " of periodic and %4% boundary conditions.")
                            % meanRhoCorr % targetMeanRho % meanRhoCorrRel % boundaryConditions.name;
                        if(meanRhoCorrRel
                           > 1e-3) // Arbitrary threshold for "large" relative offset. May need tweaking.
                            log<picLog::PHYSICS>("  - Warning: large relative offset of rho mean: %1%. The generated "
                                                 "field may be inaccurate.")
                                % meanRhoCorrRel;
                    }

                    pmacc::algorithms::forEachCell(
                        coreBorderMapper,
                        [meanRhoCorr] DEVICEONLY(auto const rhoValue) -> float_64
                        { return rhoValue.x() - meanRhoCorr; },
                        fieldRho.getGridBuffer().getDeviceBuffer());
                }

                /* calculate normalization constant */
                float_64 normRho;
                {
                    auto rhoDeviceBox = fieldRho.getDeviceDataBox().shift(numGuardCells);
                    TransformDataBox fieldTransform(
                        [rhoDeviceBox] DEVICEONLY(pmacc::DataSpace<simDim> const& idx) -> float_64
                        {
                            return pmacc::algorithms::precisionCast::precisionCast<float_64>(
                                rhoDeviceBox[idx].x() * rhoDeviceBox[idx].x());
                        });

                    normRho = std::sqrt(reduceGlobal(coreBorderSize, fieldTransform));
                }

                if(!std::isfinite(normRho))
                {
                    if(mainRank)
                        log<picLog::PHYSICS>("  - non-finite RHS norm: %1%") % normRho;
                    throw std::runtime_error("Poisson solver encountered a non-finite RHS norm");
                }

                float_64 const normalizationScale = normRho > 0.0 ? normRho : 1.0;

                // normalize rho
                pmacc::algorithms::forEachCell(
                    coreBorderMapper,
                    [normalizationScale] DEVICEONLY(auto rhoValue) -> float_64
                    { return rhoValue.x() / normalizationScale; },
                    fieldRho.getGridBuffer().getDeviceBuffer());

                // normalize v
                pmacc::algorithms::forEachCell(
                    allMapper,
                    [normalizationScale] DEVICEONLY(auto const vValue) -> float_64
                    { return vValue * sim.pic.getEps0() / normalizationScale; },
                    fieldV->fieldVBuffer->getDeviceBuffer());
                fieldV->fieldVBuffer->communication();
                boundaryConditions(*fieldV.get(), m_mappingDesc.value(), sim.pic.getEps0() / normalizationScale);

                poi::stencil(
                    coreBorderMapper,
                    poi::StencilFunc{},
                    r0Buffer->getDeviceBuffer(),
                    fieldV->fieldVBuffer->getDeviceBuffer());
                r0Buffer->communication();
                boundaryConditions(*r0Buffer, m_mappingDesc.value());

                pmacc::algorithms::forEachCell(
                    coreBorderMapper,
                    [] DEVICEONLY(auto const r0Value, auto const rhoValue) -> float_64
                    { return rhoValue.x() - r0Value; },
                    r0Buffer->getDeviceBuffer(),
                    fieldRho.getGridBuffer().getDeviceBuffer());

                if(boundaryConditions.needsSpecificMeans())
                {
                    // Set the mean to zero to counteract numerical drift in the residual.
                    auto r0Box = r0Buffer->getDeviceBuffer().getDataBox().shift(numGuardCells);

                    TransformDataBox r0Values(
                        [r0Box] DEVICEONLY(pmacc::DataSpace<simDim> const& idx) -> float_64
                        { return precisionCast<float_64>(r0Box[idx]); });

                    float_64 const globalr0Sum = reduceGlobal(coreBorderSize, r0Values);
                    float_64 const meanr0 = globalr0Sum / globalCellCount;
                    pmacc::algorithms::forEachCell(
                        coreBorderMapper,
                        [meanr0] DEVICEONLY(auto const r0Value) -> float_64 { return r0Value - meanr0; },
                        r0Buffer->getDeviceBuffer());
                }
                r0Buffer->communication();
                boundaryConditions(*r0Buffer, m_mappingDesc.value());

                pkBuffer->getDeviceBuffer().copyFrom(r0Buffer->getDeviceBuffer());
                rkBuffer->getDeviceBuffer().copyFrom(r0Buffer->getDeviceBuffer());

                float_64 rho0;
                /* rho reduction */
                {
                    auto r0Box = r0Buffer->getDeviceBuffer().getDataBox();
                    auto r0BoxBorderGuard = r0Box.shift(numGuardCells);

                    TransformDataBox fieldTransform(
                        [r0BoxBorderGuard] DEVICEONLY(pmacc::DataSpace<simDim> const& idx) -> float_64
                        { return r0BoxBorderGuard[idx] * r0BoxBorderGuard[idx]; });

                    rho0 = reduceGlobal(coreBorderSize, fieldTransform);
                }

                float_64 rho1 = rho0;
                // rho0 is the globally reduced squared norm of the initial residual.
                float_64 totalSum2 = rho0;
                int maxIterations = m_maxSolverSteps;
                int iteration = 0;
                bool foundSolution = std::sqrt(rho0) <= m_solverTolerance;

                for(; iteration < maxIterations && !foundSolution; ++iteration)
                {
                    // preconditioner
                    if(m_disablePreconditioner)
                        mpkBuffer->getDeviceBuffer().copyFrom(pkBuffer->getDeviceBuffer());
                    else
                        preconditioner(mpkBuffer, pkBuffer);

                    if(boundaryConditions.needsSpecificMeans())
                    {
                        // Set the mean back to zero to counteract numerical drift in the preconditioner.
                        auto mpkBox = mpkBuffer->getDeviceBuffer().getDataBox().shift(numGuardCells);

                        TransformDataBox mpkValues(
                            [mpkBox] DEVICEONLY(pmacc::DataSpace<simDim> const& idx) -> float_64
                            { return precisionCast<float_64>(mpkBox[idx]); });

                        float_64 const globalMpkSum = reduceGlobal(coreBorderSize, mpkValues);
                        float_64 const meanMpk = globalMpkSum / globalCellCount;

                        pmacc::algorithms::forEachCell(
                            coreBorderMapper,
                            [meanMpk] DEVICEONLY(auto const mpkValue) -> float_64 { return mpkValue - meanMpk; },
                            mpkBuffer->getDeviceBuffer());
                    }

                    // w = Ap
                    mpkBuffer->communication();
                    boundaryConditions(*mpkBuffer, m_mappingDesc.value());
                    poi::stencil(
                        coreBorderMapper,
                        poi::StencilFunc{},
                        ampkBuffer->getDeviceBuffer(),
                        mpkBuffer->getDeviceBuffer());

                    float_64 totalSum1;
                    /* local p = rw */
                    {
                        auto r0Box = r0Buffer->getDeviceBuffer().getDataBox();
                        auto r0BoxBorderGuard = r0Box.shift(numGuardCells);

                        auto ampkBox = ampkBuffer->getDeviceBuffer().getDataBox();
                        auto ampkBoxBorderGuard = ampkBox.shift(numGuardCells);

                        TransformDataBox fieldTransform(
                            [r0BoxBorderGuard,
                             ampkBoxBorderGuard] DEVICEONLY(pmacc::DataSpace<simDim> const& idx) -> float_64
                            { return r0BoxBorderGuard[idx] * ampkBoxBorderGuard[idx]; });

                        totalSum1 = reduceGlobal(coreBorderSize, fieldTransform);
                    }
                    float_64 alpha = rho0 / totalSum1;

                    // r = r - alpha * w
                    // rkBuffer has not changed since last communication
                    ampkBuffer->communication();
                    boundaryConditions(*ampkBuffer, m_mappingDesc.value());
                    pmacc::algorithms::forEachCell(
                        coreBorderMapper,
                        [alpha] DEVICEONLY(auto const rkValue, auto const ampkValue) -> float_64
                        { return rkValue - alpha * ampkValue; },
                        rkBuffer->getDeviceBuffer(),
                        ampkBuffer->getDeviceBuffer());

                    // half step convergence check
                    {
                        auto rkBox = rkBuffer->getDeviceBuffer().getDataBox();
                        auto rkBoxBorderGuard = rkBox.shift(numGuardCells);

                        TransformDataBox residualSquared(
                            [rkBoxBorderGuard] DEVICEONLY(pmacc::DataSpace<simDim> const& idx) -> float_64
                            { return rkBoxBorderGuard[idx] * rkBoxBorderGuard[idx]; });

                        totalSum2 = reduceGlobal(coreBorderSize, residualSquared);
                    }

                    if(std::sqrt(totalSum2) < m_solverTolerance)
                    {
                        // x += alpha * M^-1 p
                        fieldV->fieldVBuffer->communication();
                        boundaryConditions(
                            *fieldV.get(),
                            m_mappingDesc.value(),
                            sim.pic.getEps0() / normalizationScale);
                        pmacc::algorithms::forEachCell(
                            coreBorderMapper,
                            [alpha] DEVICEONLY(auto const vValue, auto const mpkValue) -> float_64
                            { return vValue + alpha * mpkValue; },
                            fieldV->fieldVBuffer->getDeviceBuffer(),
                            mpkBuffer->getDeviceBuffer());

                        foundSolution = true;
                        ++iteration; // increment iteration to reflect the actual number of iterations performed
                        break;
                    }

                    // preconditioner
                    if(m_disablePreconditioner)
                        zkBuffer->getDeviceBuffer().copyFrom(rkBuffer->getDeviceBuffer());
                    else
                        preconditioner(zkBuffer, rkBuffer);

                    // t = A * r
                    zkBuffer->communication();
                    boundaryConditions(*zkBuffer, m_mappingDesc.value());
                    poi::stencil(
                        coreBorderMapper,
                        poi::StencilFunc{},
                        azkBuffer->getDeviceBuffer(),
                        zkBuffer->getDeviceBuffer());

                    /* totalSum1 = azk * rk */
                    {
                        auto azkBox = azkBuffer->getDeviceBuffer().getDataBox();
                        auto azkBoxBorderGuard = azkBox.shift(numGuardCells);

                        auto rkBox = rkBuffer->getDeviceBuffer().getDataBox();
                        auto rkBoxBorderGuard = rkBox.shift(numGuardCells);

                        TransformDataBox fieldTransform(
                            [azkBoxBorderGuard,
                             rkBoxBorderGuard] DEVICEONLY(pmacc::DataSpace<simDim> const& idx) -> float_64
                            { return azkBoxBorderGuard[idx] * rkBoxBorderGuard[idx]; });

                        totalSum1 = reduceGlobal(coreBorderSize, fieldTransform);
                    }

                    /* totalSum2 = azk * azk */
                    {
                        auto azkBox = azkBuffer->getDeviceBuffer().getDataBox();
                        auto azkBoxBorderGuard = azkBox.shift(numGuardCells);

                        TransformDataBox fieldTransform(
                            [azkBoxBorderGuard] DEVICEONLY(pmacc::DataSpace<simDim> const& idx) -> float_64
                            { return azkBoxBorderGuard[idx] * azkBoxBorderGuard[idx]; });

                        totalSum2 = reduceGlobal(coreBorderSize, fieldTransform);
                    }

                    float_64 omega = totalSum1 / totalSum2;

                    // v = v + alpha * mpk + omega * zk
                    fieldV->fieldVBuffer->communication();
                    // mpkBuffer and zkBuffer have not changed since last communication
                    boundaryConditions(*fieldV.get(), m_mappingDesc.value(), sim.pic.getEps0() / normalizationScale);
                    pmacc::algorithms::forEachCell(
                        coreBorderMapper,
                        [alpha,
                         omega] DEVICEONLY(auto const vValue, auto const mpkValue, auto const zkValue) -> float_64
                        { return vValue + alpha * mpkValue + omega * zkValue; },
                        fieldV->fieldVBuffer->getDeviceBuffer(),
                        mpkBuffer->getDeviceBuffer(),
                        zkBuffer->getDeviceBuffer());

                    // rk = rk -  omega * azk
                    rkBuffer->communication();
                    azkBuffer->communication();
                    boundaryConditions(*rkBuffer, m_mappingDesc.value());
                    boundaryConditions(*azkBuffer, m_mappingDesc.value());
                    pmacc::algorithms::forEachCell(
                        coreBorderMapper,
                        [omega] DEVICEONLY(auto const rkValue, auto const azkValue) -> float_64
                        { return rkValue - omega * azkValue; },
                        rkBuffer->getDeviceBuffer(),
                        azkBuffer->getDeviceBuffer());

                    /* totalSum1 = r0 * rk */
                    {
                        auto r0Box = r0Buffer->getDeviceBuffer().getDataBox();
                        auto r0BoxBorderGuard = r0Box.shift(numGuardCells);

                        auto rkBox = rkBuffer->getDeviceBuffer().getDataBox();
                        auto rkBoxBorderGuard = rkBox.shift(numGuardCells);

                        TransformDataBox fieldTransform(
                            [r0BoxBorderGuard,
                             rkBoxBorderGuard] DEVICEONLY(pmacc::DataSpace<simDim> const& idx) -> float_64
                            { return r0BoxBorderGuard[idx] * rkBoxBorderGuard[idx]; });

                        totalSum1 = reduceGlobal(coreBorderSize, fieldTransform);
                    }
                    /* totalSum2 = rk * rk */
                    {
                        auto rkBox = rkBuffer->getDeviceBuffer().getDataBox();
                        auto rkBoxBorderGuard = rkBox.shift(numGuardCells);

                        TransformDataBox fieldTransform(
                            [rkBoxBorderGuard] DEVICEONLY(pmacc::DataSpace<simDim> const& idx) -> float_64
                            { return rkBoxBorderGuard[idx] * rkBoxBorderGuard[idx]; });

                        totalSum2 = reduceGlobal(coreBorderSize, fieldTransform);
                    }

                    // full step convergence check
                    if(std::sqrt(totalSum2) < m_solverTolerance)
                    {
                        foundSolution = true;
                        iteration++; // increment iteration to reflect the actual number of iterations performed
                        break;
                    }

                    rho1 = totalSum1;
                    float_64 beta = rho1 / rho0 * alpha / omega;
                    rho0 = rho1;

                    // pk = rk + beta * (pk - omega * ampk)
                    rkBuffer->communication();
                    // pkBuffer and ampkBuffer have not changed since last communication
                    boundaryConditions(*rkBuffer, m_mappingDesc.value());
                    pmacc::algorithms::forEachCell(
                        coreBorderMapper,
                        [beta,
                         omega] DEVICEONLY(auto const pkValue, auto const rkValue, auto const ampkValue) -> float_64
                        { return rkValue + beta * (pkValue - omega * ampkValue); },
                        pkBuffer->getDeviceBuffer(),
                        rkBuffer->getDeviceBuffer(),
                        ampkBuffer->getDeviceBuffer());

                } // for loop

                // avoid deadlock due blocking colective MPI operation
                pmacc::eventSystem::getTransactionEvent().waitForFinished();

                bool ioRank = mpiReduce.hasResult(pmacc::mpi::reduceMethods::Reduce());

                int maxGlobalIterations = 0;
                mpiReduce(
                    pmacc::math::operation::Max(),
                    &maxGlobalIterations,
                    &iteration,
                    1,
                    pmacc::mpi::reduceMethods::Reduce());

                float_64 maxGlobalNormRho = 0.0;
                mpiReduce(
                    pmacc::math::operation::Max(),
                    &maxGlobalNormRho,
                    &normRho,
                    1,
                    pmacc::mpi::reduceMethods::Reduce());

                float_64 maxGlobalTotalSum2 = 0.0;
                mpiReduce(
                    pmacc::math::operation::Max(),
                    &maxGlobalTotalSum2,
                    &totalSum2,
                    1,
                    pmacc::mpi::reduceMethods::Reduce());

                if(foundSolution)
                {
                    if(ioRank)
                        log<picLog::PHYSICS>(
                            "  - converged after %1%/%2% iterations with RHS norm=%3%, final residual norm=%4%")
                            % maxGlobalIterations % maxIterations % maxGlobalNormRho % std::sqrt(maxGlobalTotalSum2);

                    // normalize v back
                    pmacc::algorithms::forEachCell(
                        allMapper,
                        [normalizationScale] DEVICEONLY(auto const vValue) -> float_64
                        { return vValue * normalizationScale / sim.pic.getEps0(); },
                        fieldV->fieldVBuffer->getDeviceBuffer());

                    if(boundaryConditions.needsSpecificMeans())
                    {
                        // Enforce the gauge of mean V = 0. Some boundary condition require such a gauge choice.
                        auto VBox = fieldV->fieldVBuffer->getDeviceBuffer().getDataBox().shift(numGuardCells);

                        TransformDataBox VValues(
                            [VBox] DEVICEONLY(pmacc::DataSpace<simDim> const& idx) -> float_64
                            { return precisionCast<float_64>(VBox[idx]); });

                        float_64 const globalVSum = reduceGlobal(coreBorderSize, VValues);
                        float_64 const meanV = globalVSum / globalCellCount;

                        pmacc::algorithms::forEachCell(
                            coreBorderMapper,
                            [meanV] DEVICEONLY(auto const vValue) -> float_64 { return vValue - meanV; },
                            fieldV->fieldVBuffer->getDeviceBuffer());
                    }
                    fieldV->fieldVBuffer->communication();
                    boundaryConditions(*fieldV.get(), m_mappingDesc.value());

                    // compute fieldE
                    auto& eField = *dc.get<FieldE>(FieldE::getName());

                    poi::stencil(
                        coreBorderMapper,
                        poi::GetFieldEStencil{},
                        eField.getGridBuffer().getDeviceBuffer(),
                        fieldV->fieldVBuffer->getDeviceBuffer());
                    pmacc::eventSystem::setTransactionEvent(
                        eField.asyncCommunication(pmacc::eventSystem::getTransactionEvent()));
                }

                pmacc::eventSystem::getTransactionEvent().waitForFinished();
                auto endT = std::chrono::high_resolution_clock::now();
                double duration = std::chrono::duration<double>(endT - beginT).count();

                // avoid deadlock due blocking collective MPI operation
                pmacc::eventSystem::getTransactionEvent().waitForFinished();
                double globalMaxDuration = 0.0;
                mpiReduce(
                    pmacc::math::operation::Max(),
                    &globalMaxDuration,
                    &duration,
                    1,
                    pmacc::mpi::reduceMethods::Reduce());
                if(ioRank)
                    log<picLog::PHYSICS>("  - duration %1% sec") % globalMaxDuration;

                if(!foundSolution)
                {
                    if(ioRank)
                    {
                        log<picLog::PHYSICS>(
                            "  - did not converge after %1% iterations with RHS norm=%2%, final residual norm=%3%")
                            % maxGlobalIterations % maxGlobalNormRho % std::sqrt(maxGlobalTotalSum2);
                    }
                    throw std::runtime_error("Poisson solver did not converge after max iterations");
                }
            }
        } // namespace stage
    } // namespace simulation
} // namespace picongpu
