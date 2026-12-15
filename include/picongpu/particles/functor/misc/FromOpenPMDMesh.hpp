/* Copyright 2013-2026 Felix Schmitt, Rene Widera, Sergei Bastrakov, Arthur Hirsch-Passicos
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

#if (ENABLE_OPENPMD == 1)

#    pragma once

#    include "picongpu/defines.hpp"
#    include "picongpu/fields/FieldTmp.hpp"

#    include <pmacc/dataManagement/DataConnector.hpp>
#    include <pmacc/memory/buffers/GridBuffer.hpp>
#    include <pmacc/static_assert.hpp>

#    include <algorithm>
#    include <array>
#    include <cstdint>
#    include <functional>
#    include <memory>
#    include <numeric>
#    include <stdexcept>
#    include <string>
#    include <vector>

#    include <openPMD/openPMD.hpp>

namespace picongpu::particles::functor::misc
{
    namespace detail
    {
        /** Helper class to convert indices between x-y-z coordinates and a system defined by openPMD API mesh
         *
         * The latter is defined by a combination of axisLabels and dataOrder of the given mesh object.
         * Thus, the transformation is bound to the mesh object given in the constructor, not to openPMD API in
         * general. However, for brevity in this class it is called "openPMD coordinates"
         */
        class OpenPMDIndexConverter
        {
        public:
            /** Create an index converter for the given mesh
             *
             * @param mesh openPMD API mesh
             */
            OpenPMDIndexConverter(::openPMD::Mesh const& mesh)
            {
                if(mesh.dataOrder() != ::openPMD::Mesh::DataOrder::C)
                    throw std::runtime_error("Unsupported dataOrder in openPMD input mesh, only C is supported");
                auto axisLabels = std::vector<std::string>{mesh.axisLabels()};
                // When the attribute is not set, openPMD API currently makes it a vector of single "x"
                if(axisLabels.size() <= 1)
                    axisLabels = std::vector<std::string>{"x", "y", "z"};
                std::array<std::string, 3> supportedAxes = {"x", "y", "z"};
                for(uint32_t d = 0; d < simDim; d++)
                {
                    auto it = std::find(begin(supportedAxes), begin(supportedAxes) + simDim, axisLabels[d]);
                    if(it != std::end(supportedAxes))
                    {
                        openPMDAxisIndex[d] = std::distance(begin(supportedAxes), it);
                        xyzAxisIndex[openPMDAxisIndex[d]] = d;
                    }
                    else
                        throw std::runtime_error("Unsupported axis label " + axisLabels[d] + " in openPMD input mesh");
                }
            }

            /** Convert a multidimentional index from x-y-z to the openPMD coordinates
             *
             * @tparam T_Vector vector type, compatible to std::vector
             *
             * @param vector input vector
             */
            template<typename T_Vector>
            T_Vector xyzToOpenPMD(T_Vector const& vector) const
            {
                auto result = vector;
                for(uint32_t d = 0; d < simDim; d++)
                    result[openPMDAxisIndex[d]] = vector[d];
                return result;
            }

            /** Convert a multidimentional index from openPMD to the x-y-z coordinates
             *
             * @tparam T_Vector vector type, compatible to std::vector
             *
             * @param vector input vector
             */
            template<typename T_Vector>
            T_Vector openPMDToXyz(T_Vector const& vector) const
            {
                auto result = vector;
                for(uint32_t d = 0; d < simDim; d++)
                    result[xyzAxisIndex[d]] = vector[d];
                return result;
            }

            /** Convert a linear index in openPMD chunk to a multidimentional x-y-z index.
             *
             * @param openPMDLinearIndex linear index inside openPMD chunk
             * @param xyzChunkExtent multidimentional chunk extent in xyz
             */
            pmacc::DataSpace<simDim> linearToXyz(uint32_t openPMDLinearIndex, ::openPMD::Extent xyzChunkExtent) const
            {
                // Convert xyz extent to openPMD one
                auto const openPMDChunkExtent = xyzToOpenPMD(xyzChunkExtent);
                // This is index in the openPMD coordinate system, the calculation relies on the C data order
                pmacc::DataSpace<simDim> openPMDIdx;
                auto tmpIndex = openPMDLinearIndex;
                for(int32_t d = simDim - 1; d >= 0; d--)
                {
                    openPMDIdx[d] = tmpIndex % openPMDChunkExtent[d];
                    tmpIndex /= openPMDChunkExtent[d];
                }
                // Now we convert it to the xyz coordinates
                return openPMDToXyz(openPMDIdx);
            }

        private:
            // openPMDAxisIndex[0] is openPMD axis index for x, [1] - for y, [2] - for z
            pmacc::DataSpace<simDim> openPMDAxisIndex;

            // xyzAxisIndex[0] is x axis index in openPMD, [1] - y, [2] - z
            pmacc::DataSpace<simDim> xyzAxisIndex;
        };
    } // namespace detail

    /** Values of a scalar openPMD mesh as a function of the total cell index
     *
     * The constructor loads the part of the mesh that overlaps the local domain, operator() returns the value of
     * a cell on the host or the device.
     * Each value of the mesh is the value of the cell with the total cell index (index in the file + offset),
     * the indices are in (x, y, z). Cells not covered by the file get the default value.
     * Of the mesh metadata, only axisLabels and dataOrder are used to map the indices: the grid spacing and the
     * grid offset of the mesh are ignored, one value in the file is the value of one cell.
     *
     * The mesh must be scalar, of type float or double, with simDim dimensions and C data order.
     * All values read are multiplied by a factor that the caller derives from the mesh metadata, e.g. to convert
     * units with unitSI and unitDimension. The default value is not multiplied.
     *
     * Used by the TemperatureFromOpenPMD and ChargeStateFromOpenPMD manipulators. The file reading follows
     * densityProfiles::FromOpenPMDImpl (which keeps its own implementation): same index mapping, offset and
     * default value semantics, so a file written for that density profile can be used here as well.
     *
     * @attention The values are stored in FieldTmp slot 0, as densityProfiles::FromOpenPMDImpl does. Only one
     *            instance may be in use at a time, and it is valid until FieldTmp slot 0 is used for something
     *            else. Create it right before use, as the particle initialization functors do: each init step
     *            creates its own and is done with it before the next step starts.
     */
    class FromOpenPMDMesh
    {
    public:
        /** Host function returning the factor every value read from the mesh is multiplied by
         *
         * It is called once, with the mesh, before the values are read, and may throw std::runtime_error if the
         * mesh metadata does not fit.
         */
        using ScaleFunction = std::function<float_64(::openPMD::Mesh&)>;

        /** Load the part of the mesh that belongs to the local domain
         *
         * MPI collective operation: must be called by all ranks.
         *
         * @param filename openPMD series to read, the usual openPMD API naming scheme for file-based iteration
         *                 encoding is supported
         * @param datasetName name of the mesh, a plain name and not a path inside the file
         * @param iteration iteration in the file (not related to the simulation time step)
         * @param offset total cell index of the file index 0, in (x, y, z), may be negative
         * @param defaultValue value of the cells not covered by the file
         * @param description what is loaded, used in the log and in error messages
         * @param scale returns the factor applied to the values read from the file, empty for factor 1
         */
        HINLINE FromOpenPMDMesh(
            std::string const& filename,
            std::string const& datasetName,
            uint32_t const iteration,
            DataSpace<simDim> const& offset,
            float_X const defaultValue,
            std::string const& description,
            ScaleFunction const& scale = ScaleFunction{})
        {
            auto const& subGrid = Environment<simDim>::get().SubGrid();
            m_totalLocalDomainOffset = subGrid.getGlobalDomain().offset + subGrid.getLocalDomain().offset;
            load(filename, datasetName, iteration, offset, defaultValue, description, scale);
        }

        /** Value of a cell
         *
         * @param totalCellOffset total offset including all slides [in cells], must be inside the local domain
         */
        HDINLINE float_X operator()(DataSpace<simDim> const& totalCellOffset) const
        {
            auto const idx = totalCellOffset - m_totalLocalDomainOffset;
            return precisionCast<float_X>(m_deviceDataBox(idx).x());
        }

        /** Select the file to read
         *
         * @param compileTimeName file name given in a .param file, empty if not set
         * @param runtimeName file name given on the command line, empty if not set
         * @param runtimeOption name of the command line option, for the error message
         * @return compileTimeName if not empty, otherwise runtimeName
         * @throw std::runtime_error if both are empty
         */
        HINLINE static std::string selectFilename(
            std::string const& compileTimeName,
            std::string const& runtimeName,
            std::string const& runtimeOption)
        {
            if(!compileTimeName.empty())
                return compileTimeName;
            if(!runtimeName.empty())
                return runtimeName;
            throw std::runtime_error(
                "No openPMD input file: set filename in the .param file or pass --" + runtimeOption);
        }

    private:
        HINLINE void load(
            std::string const& filename,
            std::string const& datasetName,
            uint32_t const iteration,
            DataSpace<simDim> const& offset,
            float_X const defaultValue,
            std::string const& description,
            ScaleFunction const& scale)
        {
            auto& dc = Environment<>::get().DataConnector();
            PMACC_CASSERT_MSG(_please_allocate_at_least_one_FieldTmp_in_memory_param, fieldTmpNumSlots > 0);
            auto fieldTmp = dc.get<FieldTmp>(FieldTmp::getUniqueId(0));
            auto& fieldBuffer = fieldTmp->getGridBuffer();
            // Set all values to the default value, the values present in the file will be overwritten
            fieldBuffer.getHostBuffer().setValue(defaultValue);
            auto const guards = fieldBuffer.getGridLayout().guardSizeND();
            m_deviceDataBox = fieldBuffer.getDeviceBuffer().getDataBox().shift(guards);

            /* Open a series (this does not read the dataset itself).
             * This is MPI collective and so has to be done by all ranks.
             * All ranks read the same metadata, so the checks below throw on all ranks or on none.
             */
            auto& gc = Environment<simDim>::get().GridController();
            log<picLog::PHYSICS>("Loading %1% from mesh \"%2%\" of file \"%3%\"") % description % datasetName
                % filename;
            auto series = ::openPMD::Series{filename, ::openPMD::Access::READ_ONLY, gc.getCommunicator().getMPIComm()};
            auto const where = " (loading " + description + " from \"" + filename + "\")";
            if(!series.iterations.contains(iteration))
                throw std::runtime_error("openPMD iteration " + std::to_string(iteration) + " not found" + where);
            auto meshes = series.iterations[iteration].open().meshes;
            if(!meshes.contains(datasetName))
                throw std::runtime_error("openPMD mesh \"" + datasetName + "\" not found" + where);
            auto mesh = meshes[datasetName];
            if(!mesh.scalar())
                throw std::runtime_error("openPMD mesh \"" + datasetName + "\" is not a scalar mesh" + where);
            auto component = mesh[::openPMD::RecordComponent::SCALAR];
            if(component.getDimensionality() != simDim)
                throw std::runtime_error(
                    "openPMD mesh \"" + datasetName + "\" has " + std::to_string(component.getDimensionality())
                    + " dimensions, the simulation " + std::to_string(simDim) + where);

            float_64 const factor = scale ? scale(mesh) : 1.0;
            auto const indexConverter = detail::OpenPMDIndexConverter{mesh};
            auto const datasetExtent = indexConverter.openPMDToXyz(component.getExtent());

            // All indices are in PIConGPU x-y-z coordinates, unless explicitly stated otherwise
            auto const& localDomain = Environment<simDim>::get().SubGrid().getLocalDomain();
            bool readFromFile = true;
            // Where the fieldBuffer data is starting from (no guards), so inside the local domain
            auto localDataBoxStart = pmacc::DataSpace<simDim>::create(0);
            // Start and extent of the file for the local domain
            auto chunkOffset = ::openPMD::Offset(simDim, 0);
            auto chunkExtent = ::openPMD::Extent(simDim, 0);
            for(uint32_t d = 0; d < simDim; ++d)
            {
                localDataBoxStart[d] = std::max(offset[d] - m_totalLocalDomainOffset[d], 0);
                chunkOffset[d] = std::max(m_totalLocalDomainOffset[d] - offset[d], 0);
                // Here we take care, as chunkExtent is unsigned
                int32_t extent = std::min(
                    static_cast<int32_t>(localDomain.size[d] - localDataBoxStart[d]),
                    static_cast<int32_t>(datasetExtent[d]) - static_cast<int32_t>(chunkOffset[d]));
                if(extent <= 0)
                    readFromFile = false;
                else
                    chunkExtent[d] = extent;
            }

            auto hostBox = fieldBuffer.getHostBuffer().getDataBox().shift(guards + localDataBoxStart);
            auto const datatype = component.getDatatype();
            if(datatype == ::openPMD::Datatype::FLOAT)
                readChunk<float>(component, indexConverter, readFromFile, chunkOffset, chunkExtent, factor, hostBox);
            else if(datatype == ::openPMD::Datatype::DOUBLE)
                readChunk<double>(component, indexConverter, readFromFile, chunkOffset, chunkExtent, factor, hostBox);
            else
                throw std::runtime_error("openPMD mesh \"" + datasetName + "\" is neither float nor double" + where);

            // Copy host data to the device
            fieldBuffer.hostToDevice();
            eventSystem::getTransactionEvent().waitForFinished();
        }

        /** Read the local chunk of the mesh into the host buffer
         *
         * MPI collective operation: must be called by all ranks, also by those without values to read.
         *
         * @tparam T_Value type of the values in the file
         */
        template<typename T_Value, typename T_HostDataBox>
        HINLINE static void readChunk(
            ::openPMD::MeshRecordComponent& component,
            detail::OpenPMDIndexConverter const& indexConverter,
            bool const readFromFile,
            ::openPMD::Offset const& chunkOffset,
            ::openPMD::Extent const& chunkExtent,
            float_64 const factor,
            T_HostDataBox& hostDataBox);

        /** Device data box with the values
         *
         * The value at a given totalCellIdx is element (totalCellIdx - m_totalLocalDomainOffset).
         */
        PMACC_ALIGN(m_deviceDataBox, FieldTmp::DataBoxType);

        //! Total offset of the local domain in cells
        PMACC_ALIGN(m_totalLocalDomainOffset, DataSpace<simDim>);
    };

    template<typename T_Value, typename T_HostDataBox>
    HINLINE void FromOpenPMDMesh::readChunk(
        ::openPMD::MeshRecordComponent& component,
        detail::OpenPMDIndexConverter const& indexConverter,
        bool const readFromFile,
        ::openPMD::Offset const& chunkOffset,
        ::openPMD::Extent const& chunkExtent,
        float_64 const factor,
        T_HostDataBox& hostDataBox)
    {
        auto data = std::shared_ptr<T_Value>{nullptr};
        if(readFromFile)
        {
            data = component.template loadChunk<T_Value>(
                indexConverter.xyzToOpenPMD(chunkOffset),
                indexConverter.xyzToOpenPMD(chunkExtent));
        }
        // This is MPI collective and so has to be done by all ranks
        component.seriesFlush();

        if(readFromFile)
        {
            using ValueType = FieldTmp::ValueType::type;
            auto const* rawData = data.get();
            auto const numElements
                = std::accumulate(std::begin(chunkExtent), std::end(chunkExtent), 1u, std::multiplies<uint32_t>());
            for(uint32_t linearIdx = 0u; linearIdx < numElements; linearIdx++)
            {
                auto const idx = indexConverter.linearToXyz(linearIdx, chunkExtent);
                hostDataBox(idx) = static_cast<ValueType>(static_cast<float_64>(rawData[linearIdx]) * factor);
            }
        }
    }

} // namespace picongpu::particles::functor::misc

#endif
