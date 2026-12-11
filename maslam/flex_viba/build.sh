#!/usr/bin/env bash
set -euo pipefail

DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
EIGEN_INC="${EIGEN_INC:-/opt/homebrew/include/eigen3}"
if [[ ! -d "$EIGEN_INC" ]]; then
  EIGEN_INC="/usr/include/eigen3"
fi

CXX="${CXX:-}"
if [[ -z "$CXX" ]]; then
  if [[ "$(uname -s)" == "Darwin" ]]; then
    CXX="clang++"
  elif command -v g++ >/dev/null 2>&1; then
    CXX="g++"
  else
    CXX="clang++"
  fi
fi

EXTRA_FLAGS=()
LINK_FLAGS=()
MATCH_FLAGS=()
MATCH_LINK=()
if [[ "$(uname -s)" == "Darwin" ]]; then
  EXTRA_FLAGS+=(-mcpu=native -framework Accelerate)
  MATCH_EXT="dylib"
  MATCH_FLAGS+=(-mcpu=native -framework Accelerate)
else
  EXTRA_FLAGS+=(-march=native)
  MATCH_EXT="so"
  MATCH_FLAGS+=(-march=native)
  if [[ -f /usr/include/suitesparse/cholmod.h ]]; then
    echo "Detected SuiteSparse CHOLMOD -> enabling supernodal sparse Cholesky"
    EXTRA_FLAGS+=(-DUSE_CHOLMOD -I/usr/include/suitesparse)
    LINK_FLAGS+=(-lcholmod -lopenblas)
  fi
  if [[ -f /usr/include/cblas.h ]] || [[ -f /usr/include/x86_64-linux-gnu/cblas.h ]]; then
    echo "Detected CBLAS/OpenBLAS -> enabling native SGEMM in libfastmatch"
    MATCH_FLAGS+=(-DUSE_CBLAS)
    MATCH_LINK+=(-lopenblas)
  fi
fi

echo "Building flex_viba with $CXX (Eigen at $EIGEN_INC) ..."
"$CXX" -O3 -std=c++17 -DNDEBUG -I"$EIGEN_INC" -pthread "${EXTRA_FLAGS[@]}" \
  "$DIR/flex_viba.cpp" -o "$DIR/flex_viba" "${LINK_FLAGS[@]}"
echo "Built: $DIR/flex_viba"

echo "Building libfastmatch.$MATCH_EXT ..."
"$CXX" -O3 -std=c++17 -DNDEBUG -shared -fPIC -I"$EIGEN_INC" "${MATCH_FLAGS[@]}" \
  "$DIR/fast_match.cpp" -o "$DIR/libfastmatch.$MATCH_EXT" "${MATCH_LINK[@]}"
echo "Built: $DIR/libfastmatch.$MATCH_EXT"
