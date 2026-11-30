#!/bin/bash

set -euo pipefail

find src include tests examples -type f \( -iname "*.cu" -o -iname "*.cpp" -o -iname "*.hpp" -o -iname "*.cuh" \) -exec clang-format -i {} +
