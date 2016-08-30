# Introduction

Nitro is an automatic performance tuning system for GPU applications. It dynamically selects the optimal algorithmic variant to execute based on characteristics of the input data set.

# Installation

Nitro has the following prerequisites:

* [NVIDIA CUDA toolkit](https://developer.nvidia.com/cuda-toolkit) (tested with version 7.0+).
* Python 2.7+
* libSVM 3.12+
* [NVIDIA CUSP library](http://cusplibrary.github.io/)

## Building the Examples

To build the benchmarks included in the `examples/` subdirectory, the following system paths must be set:

* Set `$NITRO_ROOT` to directory where Nitro is installed.
* Add `$NITRO ROOT/src` to `$PYTHONPATH`.
* Set `$LIBSVM PATH` to directory where libSVM is installed (make sure libSVM is built).
* Add the libSVM installation directory to `$PATH` and `$LD LIBRARY PATH`.
* Set `$CUSP PATH` to directory where CUSP library is installed.
* Set `$SHADER MODEL` to the SM architecture of the GPU you have (eg.:35 for Tesla K20c).