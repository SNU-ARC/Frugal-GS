from setuptools import setup

try:
    from torch.utils.cpp_extension import BuildExtension, CUDAExtension
except ModuleNotFoundError as exc:
    if exc.name == "torch":
        raise RuntimeError(
            "PyTorch must be installed in the active build environment before "
            "building reorder_ops. Because this package builds a CUDA extension "
            "against the current CLM-GS torch install, use "
            "`pip install --no-build-isolation .` or "
            "`python setup.py build_ext --inplace` from the activated env."
        ) from exc
    raise


setup(
    name="reorder_ops",
    packages=["reorder_ops"],
    package_dir={"reorder_ops": "."},
    ext_modules=[
        CUDAExtension(
            name="reorder_ops._C",
            sources=[
                "ext.cpp",
                "average_overlap_host.cpp",
                "average_overlap.cu",
            ],
            extra_compile_args={"cxx": ["-O3"], "nvcc": ["-O3"]},
        )
    ],
    cmdclass={"build_ext": BuildExtension},
    zip_safe=False,
)
