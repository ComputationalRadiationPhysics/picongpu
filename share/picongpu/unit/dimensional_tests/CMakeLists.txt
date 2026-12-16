# Each top-level Name.cpp defines a test executable. Optional Name/*.cpp files
# are additional translation units for that executable, not standalone tests.
# Reconfigure after adding test sources so these file lists are refreshed.
file(GLOB DIMENSIONAL_TESTS "${CMAKE_CURRENT_SOURCE_DIR}/*.cpp")
foreach(dim 2 3)
    foreach(testCaseFilepath ${DIMENSIONAL_TESTS})
        get_filename_component(testCaseFilename ${testCaseFilepath} NAME)
        string(REPLACE "UT.cpp" "" testCase ${testCaseFilename})
        set(testExe "${PROJECT_NAME}-${testCase}-${dim}D")
        get_filename_component(testCaseStem ${testCaseFilepath} NAME_WE)
        file(GLOB companionSources "${CMAKE_CURRENT_SOURCE_DIR}/${testCaseStem}/*.cpp")
        set(testSources ${testCaseFilepath} ${companionSources})
        alpaka_add_executable(${testExe} ${testSources})
        target_include_directories(${testExe} BEFORE PRIVATE "${CMAKE_CURRENT_SOURCE_DIR}/../../../../include")
        target_include_directories(${testExe} BEFORE PRIVATE "${CMAKE_CURRENT_SOURCE_DIR}/include")
        target_compile_definitions(${testExe} PRIVATE TEST_DIM=${dim})
        target_link_libraries(${testExe} PUBLIC Catch2 Catch2WithMain)
        target_link_libraries(${testExe} PRIVATE pmacc::pmacc)
        add_test(
            NAME "${testCase}-${dim}D"
            COMMAND mpiexec ${MPI_RUNTIME_FLAGS} -n 1 ./${testExe}
        )
    endforeach()
    string(REPLACE "-DTEST_DIM=${dim}" "" CMAKE_CXX_FLAGS "${CMAKE_CXX_FLAGS}")
endforeach()
