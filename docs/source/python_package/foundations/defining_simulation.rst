Defining Your Simulation
========================

.. sectionauthor:: Julian Lenz

Our frontend implements the `PICMI standard <https://picmi.readthedocs.io/en/latest/standard/standard.html>`__.
This is a declarative Python interface for particle-in-cell simulation codes
standardized in the community.
We comply with the standard in the following sense:

  * If a feature of PIConGPU can be expressed in terms of the elements defined in the standard,
    we strive to do so.
  * If a feature of PIConGPU cannot be expressed as such,
    we provide an interoperable extension.
    If this feature could be of general interest,
    we strive to feed it back into the PICMI standard.
  * If the PICMI standard contains elements that are not supported by PIConGPU,
    we strive to provide a clear error message.

Very generally, a PICMI input file is a Python script
that defines and uses one or more ``Simulation`` objects.
A minimal PICMI input file is thus:

.. literalinclude:: ../snippets/defining_simulation/minimal_example.py
   :language: python
   :start-after: BEGIN-MINIMAL-EXAMPLE
   :end-before: END-MINIMAL-EXAMPLE

This short script defines a ``Simulation`` instance
with a fixed number of simulations steps to run.
The only other necessary piece of information is
the electromagnetic field solver which -- in turn -- contains information about the grid.
We will see more elements to add to a ``Simulation`` further below.

Importing the frontend
----------------------

Always import the frontend explicitly::

   from picongpu import picmi

A bare ``import picongpu`` does *not* make ``picongpu.picmi`` available;
you would get an ``AttributeError`` on first use.
The same holds for the middle layer, which you import as
``from picongpu import pypicongpu`` when you need it.

The most frequently used classes -- ``Simulation``, the grids, solvers,
lasers, species, distributions, layouts, interactions and the constants --
are re-exported directly at the :mod:`picongpu.picmi` top level,
so ``picmi.<Name>`` works for all of them.
The rule for the top level is: it holds what you pass to ``Simulation`` or
``Species`` (or a picmistandard name).
A few more specialised, but still user-facing, names are grouped one level
deeper and are not repeated at the top level.
The most important to know:

* the functor-authoring helpers live in :mod:`picongpu.picmi.particle_functor`
  -- :class:`~picongpu.picmi.particle_functor.ParticleFunctor`,
  :class:`~picongpu.picmi.particle_functor.ParticleFilter`,
  :class:`~picongpu.picmi.particle_functor.FilteredSpecies` and
  :class:`~picongpu.picmi.particle_functor.RNGArg` for parameterising a
  functor by a random number;
* the predefined unit dimensions ``I``, ``L``, ``M`` and ``T``
  (of type :class:`~picongpu.picmi.unit_dimension.UnitDimension`)
  for annotating a functor's result live in
  :mod:`picongpu.picmi.unit_dimension`;
* the diagnostics helpers -- including ``TS`` for ``TimeStepSpec``
  (see :ref:`TimeStepSpec <time-steps>`) and ``RangeSpec`` for restricted
  dumps -- live in :mod:`picongpu.picmi.diagnostics`;
* interaction inputs that are not direct ``Simulation`` inputs, such as
  ``CollisionNumericsConfig``, ``IonizationCurrent`` and
  ``EnergyConservation``, live in :mod:`picongpu.picmi.interaction`.

``Any*`` unions (for example ``AnyInteraction`` in
:mod:`picongpu.picmi.interaction`) are typing aids and are never promoted to
the top level either.

The following snippet exercises the surface;
it is executed as part of the test suite, so every name it touches is
guaranteed to resolve:

.. literalinclude:: ../snippets/defining_simulation/import_surface.py
   :language: python
   :start-after: BEGIN-IMPORT-SURFACE
   :end-before: END-IMPORT-SURFACE

Prefer the explicit ``picmi.<Name>`` form in your input files.

Input files can carry `PEP 723 inline script metadata <https://peps.python.org/pep-0723/>`__ at the top
(all snippets in the repository carry it, too).
Tools like `uv <https://docs.astral.sh/uv/>`__ and `pipx <https://pipx.pypa.io/>`__ and others can use this to install necessary dependencies on-the-fly.
We recommend this approach to fix the version of PIConGPU you are running in your script.
In order to do so, pin a concrete version (for example ``picongpu==<version>``).
This will make your input file reproducible and clearly document the version to everyone encountering it.
See :ref:`Running Your Simulation <python_package/foundations/running_simulation:Running Your Simulation>` for more details on actually running your script.

The PICMI standard defines various methods to interact with a ``Simulation`` instance.
The most useful for interacting with PIConGPU are:

:meth:`~picongpu.picmi.simulation.Simulation.run`
  Generates the PIConGPU input files,
  compiles a tailored binary and submits the simulation
  to the system given by your runtime configuration (e.g. a batch system).
  This is convenient in most scenarios.
  Note that the call returns after the submission
  (see :ref:`Running Your Simulation <python_package/foundations/running_simulation:Running Your Simulation>`
  for the details of what happens under the hood).

:meth:`~picongpu.picmi.simulation.Simulation.write_input_file`
  Only generate the PIConGPU input files.
  This can be useful in more complex workflows and/or for fine-grained control and debugging.

For other means of interacting with your simulation, see the corresponding :ref:`API Documentation <python_package/api/index:API Documentation>`.

The core building blocks
that you will combine in your input files
are grids and solvers, lasers, species with their distributions and layouts,
and the symbolic functors used to express arbitrary quantities.
Each of them has its own deep-dive page in
:ref:`Selected Topics <python_package/selected_topics/index:Selected Topics>`:

* :ref:`Grids and solvers <python_package/selected_topics/grids_and_solvers:Grids and Solvers>`
  define the simulation domain and advance the fields.
* :ref:`Lasers <python_package/selected_topics/lasers:Lasers>`
  add laser pulses to the simulation.
* :ref:`Species, distributions and layouts <python_package/selected_topics/species_distributions_layouts:Species, Distributions and Layouts>`
  describe the particles.
* :ref:`Functors, particle functors and filters <python_package/selected_topics/functors:Functors, Particle Functors and Filters>`
  express arbitrary particle quantities and analytic densities.

The separate :ref:`tutorial <python_package/tutorial:Tutorial: Setting up a simple LWFA>`
then puts them together in a complete example.
That complete input script is reproduced here for reference;
it is checked in and exercised by the documentation test suite:

.. dropdown:: The full LWFA example

   .. literalinclude:: ../snippets/defining_simulation/lwfa_example.py
      :language: python


(De-)serializing a Simulation
-----------------------------

All elements of the interface and middle layer are based on
`Pydantic <https://docs.pydantic.dev/>`__,
which provides automatic validation and (de-)serialization.
See
:ref:`(De-)Serialization and Reproducibility <python_package/selected_topics/serialization:(De-)Serialization and Reproducibility>`
for the API and the metadata that a generated setup carries.

Multiple simulations in a single script
---------------------------------------

With Python as a base language,
there's nothing hindering us from defining, manipulating or even running
multiple simulations from within a single script.
While more complex workflows will probably benefit from a full-blown workflow engine,
there are still some interesting applications for this.

As an example application we will consider
an optimization of the focal position in a Laser Wakefield Acceleration (LWFA) simulation.
It reuses the grid and the Gaussian laser of the
:ref:`LWFA tutorial <python_package/tutorial:Tutorial: Setting up a simple LWFA>`,
turning the laser focal position into a free parameter.
We can maximize the ejection of electrons from the plasma
in a particular energy range by adjusting the focal position of the laser.
Very loosely speaking:
The earlier we focus, the more energy can be transferred to the plasma.

Wrap ``Simulation`` definition into function
^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^

As a first step, it typically makes sense
to wrap the definition of our simulation into a tailored interface
exposing only those degrees of freedom we're actually interested in:

.. literalinclude:: ../snippets/defining_simulation/multiple_simulations.py
   :language: python
   :start-after: BEGIN-MS-WRAP
   :end-before: END-MS-WRAP

``make_laser`` and ``make_simulation`` fix all parameters but the laser focal position.
Note that the simulation is equipped with an ``EnergyHistogram`` diagnostic
that we will use for the post-processing below.
We will use ``make_simulation`` as a shortcut to defining many simulations
that are identical up to the laser focal position in propagation direction.

Static parameter scans
^^^^^^^^^^^^^^^^^^^^^^

In order to get a general idea where to look for optimal parameters
we will start with a static parameter scan:

.. literalinclude:: ../snippets/defining_simulation/multiple_simulations.py
   :language: python
   :start-after: BEGIN-MS-SCAN
   :end-before: END-MS-SCAN

Each simulation writes its input files and results
to its own ``scan/focal_<position>/`` directory,
so that the runs do not interfere with each other.

Post-processing
^^^^^^^^^^^^^^^

Our static parameter scan is now submitted to the cluster.
We wait for the simulations to finish (by whatever means the system provides)
and then post-process the results separately, e.g. in a second invocation of the script.
We can use the output of the ``EnergyHistogram`` diagnostic
that a run directory contains
to count the electrons in a particular energy range (given in keV)
and to plot it:

.. literalinclude:: ../snippets/defining_simulation/postprocess_histogram.py
   :language: python
   :start-after: BEGIN-POSTPROCESS-HISTOGRAM
   :end-before: END-POSTPROCESS-HISTOGRAM

Dynamic parameter scans / optimization
^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^

If we want to programmatically post-process the results in the same script,
we have to wait until all simulations have run.
As this is very system specific,
there is no generally supported method for doing so.
A best-effort helper that waits for the submitted job
on a local machine (bash) or typical slurm cluster
is included below.
It might not be portable across different systems:
it reads ``submission_information.txt``,
waits for the job to finish according to the configured submission system
and runs the generated ``link_results.sh``.
It is defensive and only acts when the corresponding files exist,
so it is a no-op for a simulation that has already run
(e.g. locally with the ``bash`` preset).
You should adapt it to your system's scheduler before relying on it.

From the above plot, you can easily read off a good estimate for the ``focal_position``.
But we want to do better and run a full optimization on the problem.
In order to do so, we define our target function as follows:
for any given focal position, this defines and runs the simulation,
then reads the results and returns the value of interest.
This function can be used in an optimization routine, for example:

.. literalinclude:: ../snippets/defining_simulation/optimize_focal_position.py
   :language: python
   :start-after: BEGIN-OPTIMIZE-FOCAL-POSITION
   :end-before: END-OPTIMIZE-FOCAL-POSITION
