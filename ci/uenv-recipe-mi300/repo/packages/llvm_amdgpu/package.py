# Copyright Spack Project Developers. See COPYRIGHT file for details.
#
# SPDX-License-Identifier: (Apache-2.0 OR MIT)

from spack_repo.builtin.packages.llvm_amdgpu.package import LlvmAmdgpu as BuiltinLlvmAmdgpu

from spack.package import *


class LlvmAmdgpu(BuiltinLlvmAmdgpu):
    # Without zstd, clang-offload-bundler --compress falls back to zlib, and
    # those bundles fail to decompress (Z_DATA_ERROR,
    # https://github.com/ROCm/rocm-libraries/issues/6085). comgr also needs zstd
    # to read zstd-compressed bundles
    # (https://github.com/eth-cscs/alps-uenv/issues/387).
    depends_on("zstd", type="link")

    def cmake_args(self):
        return super().cmake_args() + [self.define("LLVM_ENABLE_ZSTD", "FORCE_ON")]
