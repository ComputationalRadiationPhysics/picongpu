# PIConGPU Python package

Python front-end and PICMI input API for
[PIConGPU](https://github.com/ComputationalRadiationPhysics/picongpu),
the fully relativistic particle-in-cell code.

```sh
pip install picongpu
```

It generates the input files, compiles a tailored PIConGPU binary and submits
the simulation, and ships the PIConGPU C++ sources, example setups and the
`pic-create`/`pic-build` helper scripts. No pre-built binary is included: the
build targets a CUDA, HIP or CPU backend, and the compiler toolchain is not
bundled (`pic-deps` can install it). Requires Python 3.11+.

## Documentation

- Full documentation: <https://picongpu.readthedocs.io/>
- Repository and build instructions:
  <https://github.com/ComputationalRadiationPhysics/picongpu>
