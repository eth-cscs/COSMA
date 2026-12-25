# Copyright Spack Project Developers. See COPYRIGHT file for details.
#
# SPDX-License-Identifier: (Apache-2.0 OR MIT)

from spack_repo.builtin.packages.rocblas.package import Rocblas as BuiltinRocblas

from spack.package import *


class Rocblas(BuiltinRocblas):
    # point Tensile at the clang-offload-bundler of llvm-amdgpu
    patch("offload_bundler_path.patch", when="@7.2: +tensile", working_dir="shared/tensile")

    def cmake_args(self):
        args = super().cmake_args()
        if self.spec.satisfies("@7.2: +tensile"):
            bundler = join_path(self.spec["llvm-amdgpu"].prefix.bin, "clang-offload-bundler")
            args.append(self.define("Tensile_OFFLOADBUNDLER", bundler))
        return args
