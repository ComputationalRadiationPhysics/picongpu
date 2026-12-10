/*
 * Copyright 2013-2024 Alexander Matthes, Pawel Ordyna, Richard Pausch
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

// required for SIMDIM definition
#include "picongpu/defines.hpp"

#include <concepts>

#if (ENABLE_ISAAC == 1) && (SIMDIM == DIM3)

#    include "picongpu/fields/FieldTmp.hpp"
#    include "picongpu/param/isaac.param"
#    include "picongpu/particles/filter/filter.hpp"
#    include "picongpu/particles/particleToGrid/ComputeFieldValue.hpp"
#    include "picongpu/plugins/ILightweightPlugin.hpp"
#    include "picongpu/plugins/PluginRegistry.hpp"
#    include "picongpu/plugins/output/param.hpp"
#    include "picongpu/traits/Unit.hpp"

#    include <pmacc/alpakaHelper/acc.hpp>
#    include <pmacc/dataManagement/DataConnector.hpp>
#    include <pmacc/meta/Mp11.hpp>
#    include <pmacc/static_assert.hpp>

#    include <boost/fusion/include/mpl.hpp>
#    include <boost/mpl/vector.hpp>

#    define ISAAC_IDX_TYPE pmacc::IdxType
#    include <boost/fusion/container/list.hpp>
#    include <boost/fusion/container/list/list_fwd.hpp>
#    include <boost/fusion/include/as_list.hpp>
#    include <boost/fusion/include/list.hpp>
#    include <boost/fusion/include/list_fwd.hpp>

#    include <limits>

#    include <isaac.hpp>

namespace picongpu
{
    namespace isaacP
    {
        using namespace pmacc;
        using namespace ::isaac;

        ISAAC_NO_HOST_DEVICE_WARNING

        template<typename FieldType>
        class TFieldSource
        {
        public:
            static size_t const featureDim = 3;
            static const ISAAC_IDX_TYPE guardSize = 0;
            static bool const persistent = !std::is_same_v<FieldType, FieldJ>;
            typename FieldType::DataBoxType shifted;
            MappingDesc* cellDescription;

            // retrive SI unit of field (same for all 3 components)
            double const unitSI = FieldType::getUnit()[0];

            TFieldSource() : cellDescription(nullptr)
            {
            }

            TFieldSource(TFieldSource const&) = default;

            void init(MappingDesc* cellDescription)
            {
                this->cellDescription = cellDescription;
            }

            static std::string getName()
            {
                return FieldType::getName() + std::string(" field");
            }

            void update(bool enabled, void* pointer)
            {
                if(enabled)
                {
                    DataConnector& dc = Environment<simDim>::get().DataConnector();
                    auto pField = dc.get<FieldType>(FieldType::getName());
                    DataSpace<simDim> guarding = SuperCellSize::toRT() * cellDescription->getGuardingSuperCells();

                    typename FieldType::DataBoxType dataBox = pField->getDeviceDataBox();
                    shifted = dataBox.shift(guarding);
                    /* avoid deadlock between not finished pmacc tasks and potential blocking operations
                     * within ISAAC
                     */
                    eventSystem::getTransactionEvent().waitForFinished();
                }
            }

            ISAAC_NO_HOST_DEVICE_WARNING
            ISAAC_HOST_DEVICE_INLINE isaac_float_dim<featureDim> operator[](isaac_int3 const& nIndex) const
            {
                auto value = shifted(DataSpace<DIM3>(nIndex.x, nIndex.y, nIndex.z));
                return isaac_float_dim<featureDim>(value.x(), value.y(), value.z());
            }
        };

        ISAAC_NO_HOST_DEVICE_WARNING

        template<typename FrameSolver, typename ParticleType, typename ParticleFilter>
        class TFieldSource<FieldTmpOperation<FrameSolver, ParticleType, ParticleFilter>>
        {
        public:
            static size_t const featureDim = 1;
            static const ISAAC_IDX_TYPE guardSize = 0;
            static bool const persistent = false;
            typename FieldTmp::DataBoxType shifted;
            MappingDesc* cellDescription;

            // retrive SI unit of field (returns 1D vector, so still reference to 0th component needed)
            double const unitSI = FieldTmp::getUnit<FrameSolver>()[0];

            TFieldSource() : cellDescription(nullptr)
            {
            }

            TFieldSource(TFieldSource const&) = default;

            void init(MappingDesc* cellDescription)
            {
                this->cellDescription = cellDescription;
            }

            static std::string getName()
            {
                return ParticleType::FrameType::getName() + std::string(" ") + ParticleFilter::getName()
                       + std::string(" ") + FrameSolver().getName();
            }

            void update(bool enabled, void* pointer)
            {
                if(enabled)
                {
                    uint32_t* currentStep = (uint32_t*) pointer;
                    DataConnector& dc = Environment<simDim>::get().DataConnector();

                    constexpr uint32_t requiredExtraSlots
                        = particles::particleToGrid::RequiredExtraSlots<FrameSolver>::type::value;
                    PMACC_CASSERT_MSG(
                        _please_allocate_at_least_one_FieldTmp_slot_in_memory_param_or_two_when_using_combined_attributes,
                        fieldTmpNumSlots >= 1u + requiredExtraSlots);

                    auto fieldTmp = dc.get<FieldTmp>(FieldTmp::getUniqueId(0));
                    auto event = particles::particleToGrid::
                        ComputeFieldValue<CORE + BORDER, FrameSolver, ParticleType, ParticleFilter>()(
                            *fieldTmp,
                            *currentStep,
                            1u);
                    // wait for unfinished asynchronous communication
                    if(event.has_value())
                        eventSystem::setTransactionEvent(*event);
                    eventSystem::getTransactionEvent().waitForFinished();

                    DataSpace<simDim> guarding = SuperCellSize::toRT() * cellDescription->getGuardingSuperCells();
                    typename FieldTmp::DataBoxType dataBox = fieldTmp->getDeviceDataBox();
                    shifted = dataBox.shift(guarding);
                }
            }

            ISAAC_NO_HOST_DEVICE_WARNING
            ISAAC_HOST_DEVICE_INLINE isaac_float_dim<featureDim> operator[](isaac_int3 const& nIndex) const
            {
                auto value = shifted(DataSpace<DIM3>(nIndex.x, nIndex.y, nIndex.z));
                return isaac_float_dim<featureDim>(value.x());
            }
        };

        ISAAC_NO_HOST_DEVICE_WARNING

        template<typename FieldType>
        class TVectorFieldSource
        {
        public:
            static size_t const featureDim = 3;
            static const ISAAC_IDX_TYPE guardSize = 0;
            static bool const persistent = !std::is_same_v<FieldType, FieldJ>;
            typename FieldType::DataBoxType shifted;
            MappingDesc* cellDescription;

            // retrive SI unit of field (same for all 3 components)
            double const unitSI = FieldType::getUnit()[0];

            TVectorFieldSource() : cellDescription(nullptr)
            {
            }

            TVectorFieldSource(TVectorFieldSource const&) = default;

            void init(MappingDesc* cellDescription)
            {
                this->cellDescription = cellDescription;
            }

            static std::string getName()
            {
                return FieldType::getName() + std::string(" vector field");
            }

            void update(bool enabled, void* pointer)
            {
                if(enabled)
                {
                    DataConnector& dc = Environment<simDim>::get().DataConnector();
                    auto pField = dc.get<FieldType>(FieldType::getName());
                    DataSpace<simDim> guarding = SuperCellSize::toRT() * cellDescription->getGuardingSuperCells();

                    typename FieldType::DataBoxType dataBox = pField->getDeviceDataBox();
                    shifted = dataBox.shift(guarding);
                    /* avoid deadlock between not finished pmacc tasks and potential blocking operations
                     * within ISAAC
                     */
                    eventSystem::getTransactionEvent().waitForFinished();
                }
            }

            ISAAC_NO_HOST_DEVICE_WARNING
            ISAAC_HOST_DEVICE_INLINE isaac_float_dim<featureDim> operator[](isaac_int3 const& nIndex) const
            {
                auto value = shifted(DataSpace<DIM3>(nIndex.x, nIndex.y, nIndex.z));
                return isaac_float_dim<featureDim>(value.x(), value.y(), value.z());
            }
        };

        template<size_t featureDim, typename ParticlesBoxType>
        class ParticleIterator
        {
        public:
            using FramePtr = typename ParticlesBoxType::FramePtr;
            // size of the particle list
            size_t size;

            ISAAC_NO_HOST_DEVICE_WARNING
            ISAAC_HOST_DEVICE_INLINE ParticleIterator(size_t size, ParticlesBoxType pb, FramePtr firstFrame)
                : size(size)
                , pb(pb)
                , frame(firstFrame)
                , i(0)
            {
            }

            ISAAC_HOST_DEVICE_INLINE void next()
            {
                constexpr uint32_t frameSize = ParticlesBoxType::frameSize;
                // iterate particles look for next frame
                ++i;
                if(i >= frameSize)
                {
                    frame = pb.getNextFrame(frame);
                    i = 0;
                }
            }

            // returns current particle position
            ISAAC_HOST_DEVICE_INLINE isaac_float3 getPosition() const
            {
                auto const particle = frame[i];

                // storage number in the actual frame
                int const frameCellNr = particle[localCellIdx_];

                // offset in the actual superCell = cell offset in the supercell
                DataSpace<simDim> const frameCellOffset
                    = pmacc::math::mapToND(MappingDesc::SuperCellSize::toRT(), frameCellNr);

                // added offsets
                float3_X const absoluteOffset(particle[position_] + float3_X(frameCellOffset));

                // calculate scaled position
                isaac_float3 const pos(
                    absoluteOffset.x() * (1._X / float_X(MappingDesc::SuperCellSize::x::value)),
                    absoluteOffset.y() * (1._X / float_X(MappingDesc::SuperCellSize::y::value)),
                    absoluteOffset.z() * (1._X / float_X(MappingDesc::SuperCellSize::z::value)));

                return pos;
            }

            // returns particle momentum as color attribute
            ISAAC_HOST_DEVICE_INLINE isaac_float_dim<featureDim> getAttribute() const
            {
                auto const particle = frame[i];
                // divide by weighting to get single particle momentum
                float3_X const mom = particle[momentum_] / particle[weighting_];
                return isaac_float_dim<featureDim>(mom[0], mom[1], mom[2]);
            }

            // returns constant radius
            ISAAC_HOST_DEVICE_INLINE isaac_float getRadius() const
            {
                return 0.2f;
            }


        private:
            ParticlesBoxType pb;
            FramePtr frame;
            int i;
        };

        ISAAC_NO_HOST_DEVICE_WARNING

        template<typename ParticlesType>
        class ParticleSource
        {
            using ParticlesBoxType = typename ParticlesType::ParticlesBoxType;
            using FramePtr = typename ParticlesBoxType::FramePtr;
            using FrameType = typename ParticlesBoxType::FrameType;

        public:
            static size_t const featureDim = 3;
            DataSpace<simDim> guarding;

            // retrive SI unit of particle attribute (same for all components)
            double const unitSI = traits::Unit<picongpu::momentum>::get()[0];

            ISAAC_HOST_INLINE static std::string getName()
            {
                return ParticlesType::FrameType::getName() + std::string(" particle");
            }

            pmacc::memory::Array<ParticlesBoxType, 1> pb;

            void update(bool enabled, void* pointer)
            {
                // update movingWindow cells
                if(enabled)
                {
                    DataConnector& dc = Environment<>::get().DataConnector();
                    auto particles = dc.get<ParticlesType>(ParticlesType::FrameType::getName());
                    pb[0] = particles->getDeviceParticlesBox();

                    guarding = GuardSize::toRT();
                }
            }

            // returns particleIterator with correct featureDim and cell specific particlebox
            ISAAC_NO_HOST_DEVICE_WARNING
            ISAAC_HOST_DEVICE_INLINE ParticleIterator<featureDim, ParticlesBoxType> getIterator(
                isaac_uint3 const& local_grid_coord) const
            {
                DataSpace<simDim> const superCellIdx(
                    local_grid_coord.x + guarding[0],
                    local_grid_coord.y + guarding[1],
                    local_grid_coord.z + guarding[2]);
                auto& superCell = pb[0].getSuperCell(superCellIdx);
                size_t size = superCell.getNumParticles();
                FramePtr currentFrame = pb[0].getFirstFrame(superCellIdx);
                return ParticleIterator<featureDim, ParticlesBoxType>(size, pb[0], currentFrame);
            }
        };

        struct SourceInitIterator
        {
            template<typename TSource, typename TCellDescription>
            void operator()(int const I, TSource& s, TCellDescription& c) const
            {
                s.init(c);
            }
        };

        // Converts any variadic type list (e.g. mp11's mp_list<>) back to an MPL sequence and then to a fusion list,
        // which is needed by isaac
        template<typename L>
        using ListForIsaac = typename boost::fusion::result_of::as_list<pmacc::mp_rename<L, boost::mpl::vector>>::type;

        class IsaacPlugin : public ILightweightPlugin
        {
        public:
            static const ISAAC_IDX_TYPE textureDim = 1024;
            using SourceList = ListForIsaac<pmacc::mp_transform<TFieldSource, Fields_Seq>>;
            using VectorFieldSourceList = ListForIsaac<pmacc::mp_transform<TVectorFieldSource, VectorFields_Seq>>;
            using ParticleList = ListForIsaac<pmacc::mp_transform<ParticleSource, Particle_Seq>>;

            using VisualizationType = IsaacVisualization<
                pmacc::HostDevice,
                pmacc::Acc<DIM3>,
                pmacc::ComputeDeviceQueue,
                pmacc::AlpakaDim<DIM3>,
                SourceList,
                VectorFieldSourceList,
                ParticleList,
                textureDim,
#    if (ISAAC_STEREO == 0)
                isaac::DefaultController,
                isaac::DefaultCompositor
#    else
                isaac::StereoController,
#        if (ISAAC_STEREO == 1)
                isaac::StereoCompositorSideBySide<isaac::StereoController>
#        else
                isaac::StereoCompositorAnaglyph<isaac::StereoController, 0x0000'00FF, 0x00FF'FF00>
#        endif
#    endif
                >;

            std::unique_ptr<VisualizationType> visualization;

            static_assert(std::is_trivially_copyable<std::decay_t<VectorFieldSourceList>>::value);

            IsaacPlugin()
            {
                Environment<>::get().PluginConnector().registerPlugin(this);
            }

            std::string pluginGetName() const override
            {
                return "IsaacPlugin";
            }

            void writeTimes(int time)
            {
                if(rank == 0)
                {
                    int min = std::numeric_limits<int>::max();
                    int max = 0;
                    int average = 0;
                    std::vector<int> times(numProc);
                    MPI_Gather(&time, 1, MPI_INT, times.data(), 1, MPI_INT, 0, MPI_COMM_WORLD);
                    for(int i = 0; i < numProc; i++)
                    {
                        min = (times[i] < min) ? times[i] : min;
                        max = (times[i] > max) ? times[i] : max;
                        average += times[i];
                    }
                    average /= numProc;
                    timingsFile << min << "," << max << "," << average << ",";
                }
                else
                {
                    MPI_Gather(&time, 1, MPI_INT, NULL, 0, MPI_INT, 0, MPI_COMM_WORLD);
                }
            }

            void benchmark(bool pause)
            {
                if(recording && !pause && runSteps >= 0)
                {
                    if(rank == 0)
                    {
                        json_t* feedback = json_object();
                        json_t* array = json_array();
                        if(runSteps < 360)
                        {
                            json_array_append_new(array, json_real(1.0));
                            json_array_append_new(array, json_real(0.0));
                            json_array_append_new(array, json_real(0.0));
                        }
                        else if(runSteps < 720)
                        {
                            json_array_append_new(array, json_real(0.0));
                            json_array_append_new(array, json_real(1.0));
                            json_array_append_new(array, json_real(0.0));
                        }
                        else if(runSteps < 1080)
                        {
                            json_array_append_new(array, json_real(0.0));
                            json_array_append_new(array, json_real(0.0));
                            json_array_append_new(array, json_real(1.0));
                        }
                        else
                        {
                            json_array_append_new(array, json_real(1.0));
                            json_array_append_new(array, json_real(1.0));
                            json_array_append_new(array, json_real(1.0));
                        }
                        json_array_append_new(array, json_real(1.0));
                        json_object_set_new(feedback, "rotation axis", array);
                        visualization->getCommunicator()->setMessage(feedback);

                        timingsFile << runSteps << ",";
                    }
                    writeTimes(simulationTime);
                    writeTimes(drawingTime);
                    writeTimes(visualization->kernelTime);
                    writeTimes(visualization->mergeTime);
                    writeTimes(visualization->videoSendTime);
                    writeTimes(visualization->copyTime);
                    writeTimes(visualization->sortingTime);
                    writeTimes(visualization->bufferTime);
                    writeTimes(visualization->advectionTime);
                    writeTimes(visualization->advectionBorderTime);
                    writeTimes(visualization->optimizationBufferTime);
                    timingsFile << "\n";

                    if(rank == 0 && timingsFile && runSteps == 1440)
                    {
                        timingsFile.close();
                        recording = false;
                    }
                }
            }

            void notify(uint32_t currentStep) override
            {
                if(recording)
                {
                    // guarantee for benchmarking run that all simulation related mpi communication is finished
                    eventSystem::getTransactionEvent().waitForFinished();
                }
                simulationTime = getTicksUs() - lastNotify;
                step++;
                if(step >= renderInterval)
                {
                    step = 0;
                    bool pause = false;
                    do
                    {
                        // update of the position for moving window simulations
                        if(movingWindow)
                        {
                            Window window(MovingWindow::getInstance().getWindow(currentStep));
                            isaac_int3 position;
                            SubGrid<simDim> const& subGrid = Environment<simDim>::get().SubGrid();
                            GridController<simDim>& gc = Environment<simDim>::get().GridController();

                            for(ISAAC_IDX_TYPE i = 0; i < 3; ++i)
                            {
                                if(gc.getPosition()[1] == 0) // first gpu
                                {
                                    position[i] = isaac_int(window.localDimensions.offset[i])
                                                  + isaac_int(window.localDimensions.size[i])
                                                  - isaac_int(subGrid.getLocalDomain().size[i]);
                                }
                                else
                                {
                                    position[i] = isaac_int(window.localDimensions.offset[i]);
                                }
                            }
                            visualization->updatePosition(position);
                            visualization->updateBounding();

                            isaac::Neighbours<isaac_int> neighbourIds;
                            for(uint32_t exchange = 0u; exchange < 27; ++exchange)
                            {
                                neighbourIds.array[exchange] = gc.getCommunicator().ExchangeTypeToRank(exchange);
                            }
                            visualization->updateNeighbours(neighbourIds);
                        }
                        if(rank == 0 && visualization->kernelTime)
                        {
                            json_object_set_new(
                                visualization->getJsonMetaRoot(),
                                "time step",
                                json_integer(currentStep));
                            json_object_set_new(
                                visualization->getJsonMetaRoot(),
                                "drawing_time",
                                json_integer(drawingTime));
                            json_object_set_new(
                                visualization->getJsonMetaRoot(),
                                "simulation_time",
                                json_integer(simulationTime));
                            json_object_set_new(
                                visualization->getJsonMetaRoot(),
                                "cell count",
                                json_integer(cellCount));
                            json_object_set_new(
                                visualization->getJsonMetaRoot(),
                                "particle count",
                                json_integer(particleCount));
                            json_object_set(visualization->getJsonMetaRoot(), "SI unit factors", jsonUnitArray);
                        }
                        uint64_t start = getTicksUs();
                        json_t* meta = visualization->doVisualization(META_MASTER, &currentStep, !pause);
                        // json_t* meta = nullptr;
                        drawingTime = getTicksUs() - start;
                        benchmark(pause);
                        json_t* jsonPause = nullptr;
                        if(meta && (jsonPause = json_object_get(meta, "pause")) && json_boolean_value(jsonPause))
                            pause = !pause;
                        if(meta && json_integer_value(json_object_get(meta, "exit")))
                            exit(1);
                        json_t* js;
                        if(meta && (js = json_object_get(meta, "interval")))
                        {
                            renderInterval = math::max(int(1), int(json_integer_value(js)));
                            // Feedback for other clients than the changing one
                            if(rank == 0)
                                json_object_set_new(
                                    visualization->getJsonMetaRoot(),
                                    "interval",
                                    json_integer(renderInterval));
                        }
                        json_decref(meta);
                        if(directPause)
                        {
                            pause = true;
                            directPause = false;
                        }
                    } while(pause);
                }
                runSteps++;
                lastNotify = getTicksUs();
            }

            void pluginRegisterHelp(po::options_description& desc) override
            {
                /* register command line parameters for your plugin */
                desc.add_options()(
                    "isaac.period",
                    po::value<std::string>(&notifyPeriod),
                    "Enable IsaacPlugin [for each n-th step].")(
                    "isaac.name",
                    po::value<std::string>(&name)->default_value("default"),
                    "The name of the simulation. Default is \"default\".")(
                    "isaac.url",
                    po::value<std::string>(&url)->default_value("localhost"),
                    "The url of the isaac server to connect to. Default is \"localhost\".")(
                    "isaac.port",
                    po::value<uint16_t>(&port)->default_value(2460),
                    "The port of the isaac server to connect to. Default is 2460.")(
                    "isaac.width",
                    po::value<uint32_t>(&width)->default_value(1024),
                    "The width per isaac framebuffer. Default is 1024.")(
                    "isaac.height",
                    po::value<uint32_t>(&height)->default_value(768),
                    "The height per isaac framebuffer. Default is 768.")(
                    "isaac.directPause",
                    po::value<bool>(&directPause)->default_value(false),
                    "Direct pausing after starting simulation. Default is false.")(
                    "isaac.quality",
                    po::value<uint32_t>(&jpeg_quality)->default_value(90),
                    "JPEG quality. Default is 90.")(
                    "isaac.reconnect",
                    po::value<bool>(&reconnect)->default_value(true),
                    "Trying to reconnect every time an image is rendered if the connection is lost or could never "
                    "established at all.")(
                    "isaac.timingsFilename",
                    po::value<std::string>(&timingsFilename)->default_value(""),
                    "Filename for dumping ISAAC timings.");
            }

            void setMappingDescription(MappingDesc* cellDescription) override
            {
                this->cellDescription = cellDescription;
            }

            /** Append SI unit conversion factors of source to JSON array.
             *
             * @tParam T_Source ISAAC source for scalar- or vector field or particles
             * @tParam T_JsonRoot JSON array
             */
            struct unitSIToJson
            {
                template<typename T_Source, typename T_JsonRoot>
                void operator()(int const I, T_Source const& source, T_JsonRoot& jsonRoot) const
                {
                    double const unitSI = source.unitSI;
                    json_array_append_new(jsonRoot, json_real(unitSI));
                }
            };

        private:
            MappingDesc* cellDescription = nullptr;
            std::string notifyPeriod;
            std::string url;
            std::string name;
            uint16_t port;
            uint32_t count;
            uint32_t width;
            uint32_t height;
            uint32_t jpeg_quality;
            int rank;
            int numProc;
            bool movingWindow = false;
            SourceList sources;
            VectorFieldSourceList vecFieldSources;
            ParticleList particleSources;
            /** render interval within the notify period
             *
             * render each n-th time step within an interval defined by notifyPeriod
             */
            uint32_t renderInterval = 1;
            uint32_t step = 0;
            int drawingTime = 0;
            int simulationTime = 0;
            bool directPause = false;
            uint64_t cellCount = 0;
            uint64_t particleCount = 0;
            uint64_t lastNotify = 0;
            bool reconnect = false;
            json_t* jsonUnitArray = json_array();

            // storage for timings and control variables
            bool timingsFileExist = false;
            bool recording = false;
            int runSteps = 0;
            std::ofstream timingsFile;
            std::string timingsFilename;

            void pluginLoad() override
            {
                if(!notifyPeriod.empty())
                {
                    MPI_Comm_rank(MPI_COMM_WORLD, &rank);
                    MPI_Comm_size(MPI_COMM_WORLD, &numProc);
                    if(MovingWindow::getInstance().isEnabled())
                        movingWindow = true;
                    isaac_float minCellSize = math::min(
                        sim.pic.getCellSize()[0],
                        math::min(sim.pic.getCellSize()[1], sim.pic.getCellSize()[2]));
                    isaac_float3 cellSizeFactor(
                        sim.pic.getCellSize()[0] / minCellSize,
                        sim.pic.getCellSize()[1] / minCellSize,
                        sim.pic.getCellSize()[2] / minCellSize);

                    SubGrid<simDim> const& subGrid = Environment<simDim>::get().SubGrid();

                    isaac_size2 framebuffer_size = {pmacc::IdxType(width), pmacc::IdxType(height)};

                    forEachParams(sources, SourceInitIterator(), cellDescription);
                    forEachParams(vecFieldSources, SourceInitIterator(), cellDescription);

                    isaac_size3 globalSize;
                    isaac_size3 localSize;
                    isaac_size3 particleSize;
                    isaac_size3 position;
                    for(ISAAC_IDX_TYPE i = 0; i < 3; ++i)
                    {
                        globalSize[i] = MovingWindow::getInstance().getWindow(0).globalDimensions.size[i];
                        localSize[i] = subGrid.getLocalDomain().size[i];
                        particleSize[i] = subGrid.getLocalDomain().size[i] / SuperCellSize::toRT()[i];
                        position[i] = subGrid.getLocalDomain().offset[i];
                    }
                    visualization = std::make_unique<VisualizationType>(
                        pmacc::manager::Device<pmacc::HostDevice>::get().current(),
                        pmacc::manager::Device<pmacc::ComputeDevice>::get().current(),
                        eventSystem::getComputeDeviceQueue(pmacc::ITask::TASK_DEVICE)->getAlpakaQueue(),
                        name,
                        0,
                        url,
                        port,
                        framebuffer_size,
                        globalSize,
                        localSize,
                        particleSize,
                        position,
                        sources,
                        vecFieldSources,
                        particleSources,
                        cellSizeFactor);
                    visualization->setJpegQuality(jpeg_quality);

                    if(rank == 0)
                    {
                        auto& gc = Environment<simDim>::get().GridController();

                        for(uint32_t exchange = 1u; exchange < 27; ++exchange)
                        {
                            int neighborRank = gc.getCommunicator().ExchangeTypeToRank(exchange);
                            std::cout << exchange << ": " << neighborRank << std::endl;
                        }
                    }

                    isaac::Neighbours<isaac_int> neighbourIds;
                    auto& gc = Environment<simDim>::get().GridController();

                    for(uint32_t exchange = 0u; exchange < 27; ++exchange)
                    {
                        neighbourIds.array[exchange] = gc.getCommunicator().ExchangeTypeToRank(exchange);
                    }
                    visualization->updateNeighbours(neighbourIds);
                    // Defining the later periodicly sent meta data
                    if(rank == 0)
                    {
                        json_object_set_new(visualization->getJsonMetaRoot(), "time step", json_string("Time step"));
                        json_object_set_new(
                            visualization->getJsonMetaRoot(),
                            "drawing time",
                            json_string("Drawing time in us"));
                        json_object_set_new(
                            visualization->getJsonMetaRoot(),
                            "simulation time",
                            json_string("Simulation time in us"));
                        json_object_set_new(
                            visualization->getJsonMetaRoot(),
                            "cell count",
                            json_string("Total numbers of cells"));
                        json_object_set_new(
                            visualization->getJsonMetaRoot(),
                            "particle count",
                            json_string("Total numbers of particles"));
                        json_object_set_new(
                            visualization->getJsonMetaRoot(),
                            "SI unit factors",
                            json_string("List of conversion factors from PIC to SI units"));
                    }
                    CommunicatorSetting communicatorBehaviour = reconnect ? RetryEverySend : ReturnAtError;
                    if(visualization->init(communicatorBehaviour) != 0)
                    {
                        if(rank == 0)
                            log<picLog::INPUT_OUTPUT>("ISAAC Init failed, disable plugin");
                        notifyPeriod = "";
                    }
                    else
                    {
                        uint64_t const localNrOfCells = static_cast<uint64_t>(
                            cellDescription->getGridLayout().sizeWithoutGuardND().productOfComponents());
                        cellCount = localNrOfCells * static_cast<uint64_t>(numProc);
                        particleCount = localNrOfCells
                                        * static_cast<uint64_t>(
                                            TYPICAL_PARTICLES_PER_CELL
                                            * (pmacc::mp_size<VectorAllSpecies>::type::value) * numProc);
                        lastNotify = getTicksUs();

                        // add unitSI conversion factors array for meta data
                        forEachParams(sources, unitSIToJson(), jsonUnitArray);
                        forEachParams(vecFieldSources, unitSIToJson(), jsonUnitArray);
                        forEachParams(particleSources, unitSIToJson(), jsonUnitArray);

                        if(rank == 0)
                        {
                            log<picLog::INPUT_OUTPUT>("ISAAC Init succeded");
                        }
                    }
                    if(rank == 0)
                    {
                        json_t* feedback = json_object();
                        json_t* array = json_array();
                        json_array_append_new(array, json_real(1.0));
                        json_array_append_new(array, json_real(1.0));
                        json_array_append_new(array, json_real(0.0));
                        json_array_append_new(array, json_real(1.0));
                        json_object_set_new(feedback, "rotation axis", array);
                        visualization->getCommunicator()->setMessage(feedback);

                        if(!timingsFilename.empty())
                        {
                            // Initialization if benchmarking run is started
                            timingsFile.open(timingsFilename, std::ios::out | std::ios::trunc);
                            std::cout << "Benchmark start filename: " << timingsFilename << std::endl;
                            if(timingsFile)
                                std::cout << "File was opened!" << std::endl;
                            else
                                std::cout << "File couldn't be opened!" << std::endl;
                            timingsFile << "Timestep,";
                            timingsFile << "min-sim,max-sim,average-sim,"
                                        << "min-vis,max-vis,average-vis,"
                                        << "min-kernel,max-kernel,average-kernel,"
                                        << "min-merge,max-merge,average-merge,"
                                        << "min-videoSend,max-videoSend,average-videoSend,"
                                        << "min-copy,max-copy,average-copy,"
                                        << "min-sorting,max-sorting,average-sorting,"
                                        << "min-buffer,max-buffer,average-buffer,"
                                        << "min-advection,max-advection,average-advection,"
                                        << "min-advectionBorder,max-advectionBorder,average-advectionBorder,"
                                        << "min-optimizationBuffer,max-optimizationBuffer,average-optimizationBuffer"
                                        << "\n";
                            json_t* feedback = json_object();
                            json_t* weights = json_array();
                            json_array_append_new(weights, json_real(double(7.0)));
                            json_array_append_new(weights, json_real(double(7.0)));
                            json_array_append_new(weights, json_real(double(7.0)));
                            json_array_append_new(weights, json_real(double(0.0)));
                            json_array_append_new(weights, json_real(double(0.0)));
                            json_object_set_new(feedback, "weight", weights);
                            json_t* isoThresholds = json_array();
                            json_array_append_new(isoThresholds, json_real(double(1.0)));
                            json_array_append_new(isoThresholds, json_real(double(1.0)));
                            json_array_append_new(isoThresholds, json_real(double(1.0)));
                            json_object_set_new(feedback, "iso threshold", isoThresholds);
                            json_object_set_new(feedback, "interpolation", json_boolean(true));
                            json_object_set_new(feedback, "distance relative", json_real(2.5));
                            visualization->getCommunicator()->setMessage(feedback);
                        }
                    }
                    if(!timingsFilename.empty())
                        recording = true;
                }
                Environment<>::get().PluginConnector().setNotificationPeriod(this, notifyPeriod);
            }

            void pluginUnload() override
            {
                if(!notifyPeriod.empty())
                {
                    visualization.reset(nullptr);
                    if(rank == 0)
                        log<picLog::INPUT_OUTPUT>("ISAAC finished");
                }
            }
        };

    } // namespace isaacP
} // namespace picongpu

namespace alpaka
{

    /** Define these lists as trivially copyable but only if they differ to other lists used by ISAAC to avoid multiple
     * definitions.
     */
    template<typename T>
    requires(std::same_as<T, typename picongpu::isaacP::IsaacPlugin::SourceList>)
    struct IsKernelArgumentTriviallyCopyable<T> : std::true_type
    {
    };

    template<typename T>
    requires(
        std::same_as<T, typename picongpu::isaacP::IsaacPlugin::VectorFieldSourceList>
        && !std::same_as<
            typename picongpu::isaacP::IsaacPlugin::SourceList,
            typename picongpu::isaacP::IsaacPlugin::VectorFieldSourceList>)
    struct IsKernelArgumentTriviallyCopyable<T> : std::true_type
    {
    };

    template<typename T>
    requires(
        std::same_as<T, typename picongpu::isaacP::IsaacPlugin::ParticleList>
        && !std::same_as<
            typename picongpu::isaacP::IsaacPlugin::SourceList,
            typename picongpu::isaacP::IsaacPlugin::ParticleList>
        && !std::same_as<
            typename picongpu::isaacP::IsaacPlugin::VectorFieldSourceList,
            typename picongpu::isaacP::IsaacPlugin::ParticleList>)
    struct IsKernelArgumentTriviallyCopyable<T> : std::true_type
    {
    };
} // namespace alpaka

PIC_REGISTER_PLUGIN(isaacP::IsaacPlugin);
#endif
