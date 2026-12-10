#!/bin/bash
set -ex
export DEBIAN_FRONTEND=noninteractive
apt-get update -qq && apt-get install -y -qq libedit2 ninja-build wget git lsb-release software-properties-common gnupg >/dev/null
cd /root
wget -q --no-check-certificate https://apt.llvm.org/llvm.sh && chmod +x llvm.sh && ./llvm.sh 16 all >/dev/null
ln -sf $(which llvm-config-16) /usr/local/bin/llvm-config
[ -d atim ] || git clone -q -b artifact https://github.com/yongwonshin/atim.git
cd atim && git submodule update --init --recursive -q
source "$(/root/miniconda3/bin/conda info --base)/etc/profile.d/conda.sh"
conda env list | grep -q atim-venv || conda env create -q -f isca-artifact/atim-env.yml
conda activate atim-venv
rm -rf build; mkdir build && cd build && cp ../cmake/config.cmake . && cmake .. -G Ninja >/dev/null && ninja -j 44
echo SETUP_DONE
