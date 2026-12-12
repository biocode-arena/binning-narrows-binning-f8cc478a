#!/bin/sh
set -eu
cd -- "$(dirname -- "$0")"
"${CXX:-g++}" -std=c++17 -O3 -DNDEBUG -fPIC -shared -pthread native.cpp -o narrows.so
