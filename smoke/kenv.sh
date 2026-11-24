K=~/projects/neurips-2026-mlintern-repro-ruoning/repos/KGO
export PATH=$K/.venv/bin:$K/.cuda/bin:/usr/lib/wsl/lib:/usr/bin:/bin
export CUDA_HOME=$K/.cuda
export CPATH=$K/.cuda/targets/x86_64-linux/include
export LIBRARY_PATH=$K/.cuda/lib:$K/.cuda/targets/x86_64-linux/lib
export LD_LIBRARY_PATH=$K/.cuda/lib:$K/.venv/lib/python3.10/site-packages/nvidia/cublas/lib
cd $K/ProbTS
NV=$K/.venv/lib/python3.10/site-packages/nvidia
for d in $NV/*/include; do export CPATH=$CPATH:$d; done
export NVCC_PREPEND_FLAGS="-allow-unsupported-compiler"
export CC=$K/.cuda/bin/x86_64-conda-linux-gnu-gcc CXX=$K/.cuda/bin/x86_64-conda-linux-gnu-g++ CUDAHOSTCXX=$K/.cuda/bin/x86_64-conda-linux-gnu-g++
export NVCC_PREPEND_FLAGS="-ccbin $CXX"
