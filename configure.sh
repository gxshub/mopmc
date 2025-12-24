#!/bin/bash

export ARCH=$(dpkg --print-architecture)
if [[ $ARCH != "amd64" ]] ; then
  tar -xvzf ./misc/lp_solve_5.5.2.11_source.tar.gz ; \
  cd ./lp_solve_5.5/lpsolve55 ; sh ccc ; cd .. ; cd .. ; \
  mv ./lp_solve_5.5/lpsolve55/bin/ux64/liblpsolve55.a ./third_party/lpSolve ; \
  mv ./lp_solve_5.5/lpsolve55/bin/ux64/liblpsolve55.so ./third_party/lpSolve
fi

cd ./build ; $CMAKE_HOME/bin/cmake -DCMAKE_CUDA_COMPILER=/usr/local/cuda/bin/nvcc .. # -Wno-dev -DCMAKE_EXPORT_COMPILE_COMMANDS=1