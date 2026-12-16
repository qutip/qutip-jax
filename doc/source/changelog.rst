**********
Change Log
**********

QuTiP JAX 0.2.0 (2026-12-XX)
============================

Requirements
------------

- Require Python 3.12 or newer.
- Require QuTiP 5.4.0 or newer.

Features
--------

- Add a JAX specialization for QuTiP's einsum operations. (#101)
- Support QuTiP's updated integrator interface. (#102, #105)
- Add the ``isherm`` argument to the JAX matrix square root. (#99)

Bug Fixes
---------

- Fix restoration of Diffrax integrator state. (#134)
- Fix multiplication of JIT-compiled coefficients. (#128)
- Update JAX coefficient argument handling for QuTiP. (#131)
- Preserve additional Qobj attributes in JAX tree representations. (#104)

QuTiP JAX 0.1.1 (2025-05-29)
============================

- Update compatibility with newer JAX versions.

QuTiP JAX 0.1.0 (2025-01-31)
============================

- Add ``set_as_default()`` to switch between NumPy and JAX backends.
- Update compatibility with the JAX version available at release time.
