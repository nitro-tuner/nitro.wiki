# Introduction

Nitro is an automatic performance tuning system for GPU applications. It dynamically selects the optimal algorithmic variant to execute based on characteristics of the input data set. This guide provides an overview of the framework and describes how to tune your applications using Nitro. For more details, including detailed descriptions and performance results, please refer to our [IPDPS 2014 paper](http://sauravm.net/docs/nitro_ipdps2014.pdf).

# Installation

Nitro has the following prerequisites:

* [NVIDIA CUDA toolkit](https://developer.nvidia.com/cuda-toolkit) (tested with version 7.0+).
* Python 2.7+
* libSVM 3.12+
* (Optional, for the SpMV example) [NVIDIA CUSP library](http://cusplibrary.github.io/)

## Building the Examples

To build the benchmarks included in the `examples/` subdirectory, the following system paths must be set:

* Set `$NITRO_ROOT` to directory where Nitro is installed.
* Add `$NITRO ROOT/src` to `$PYTHONPATH`.
* Set `$LIBSVM PATH` to directory where libSVM is installed (make sure libSVM is built).
* Add the libSVM installation directory to `$PATH` and `$LD LIBRARY PATH`.
* Set `$CUSP PATH` to directory where CUSP library is installed.
* Set `$SHADER MODEL` to the SM architecture of the GPU you have (eg.:35 for Tesla K20c).

# System Architecture

Nitro consists of two parts:

* A Header-only C++ template library
* A Python-based autotuning interface

An existing application can be integrated with Nitro by (1) specifying code variants, features and constraints within the application code using Nitro’s C++ library, (2) building a customized autotuner for the application using Nitro’s Python interface, and (3) specifying training data and (optionally) testing data. The Python interface allows users to customize various aspects of the tuning process such as toggling constraints, specifying which classifier to use, classifier properties etc.

## Tuning Process

Given a set of code/algorithmic variants (hereafter referred to as _code variants_), and a set of features associated with each, Nitro selects the optimal (w.r.t some metric such as performance) variant for the given input and architecture. To accomplish this, Nitro builds a classification model from user-provided training data. This classification model is then used to predict the code variant to execute. Each feature is a user-defined function that describes a characteristic of the input. For example, average out-degree of a graph or the number of rows in a matrix.