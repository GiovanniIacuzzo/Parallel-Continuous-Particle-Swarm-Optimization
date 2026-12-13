#!/usr/bin/env bash
set -eu
cd "$(dirname "$0")/.."
mkdir -p build
flags=(-O3 -DNDEBUG -std=c++20 -pthread -ffp-contract=off -DCPSO_STUDY2 -Icpp/include)
src=(study2/native.cpp cpp/src/{optimizer,analytic_propagator,topology,random_stream}.cpp)
"${CXX:-c++}" --version >build/compiler.txt
"${CXX:-c++}" "${flags[@]}" -DCPSO_LIGHT_TIMING "${src[@]}" -o build/scaling
"${CXX:-c++}" "${flags[@]}" "${src[@]}" -o build/profile
"${CXX:-c++}" "${flags[@]}" study2/convergence.cpp -o build/convergence
