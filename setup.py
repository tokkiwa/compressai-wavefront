"""Setup script for compressai-wavefront package."""

import os
from setuptools import setup, find_packages

# Check if torch is available for C++ extension
try:
    import torch
    from torch.utils.cpp_extension import BuildExtension, CppExtension
    HAS_TORCH = True
except ImportError:
    HAS_TORCH = False

with open("README.md", "r", encoding="utf-8") as fh:
    long_description = fh.read()

# C++ extension configuration
ext_modules = []
cmdclass = {}

if HAS_TORCH:
    cpp_ext_dir = os.path.join(os.path.dirname(__file__), "src", "cpp_ext", "rans")
    ext_modules = [
        CppExtension(
            name="wavefront_model.torch_ans",
            sources=[os.path.join(cpp_ext_dir, "torch_rans_interface.cpp")],
            include_dirs=[cpp_ext_dir],
            extra_compile_args=["-O3", "-std=c++17"],
        )
    ]
    cmdclass = {"build_ext": BuildExtension}

setup(
    name="compressai-wavefront",
    version="0.2.0",
    author="Your Name",
    author_email="your.email@example.com",
    description="Wavefront-parallelized autoregressive image compression",
    long_description=long_description,
    long_description_content_type="text/markdown",
    url="https://github.com/yourusername/compressai-wavefront",
    package_dir={"": "src"},
    packages=find_packages(where="src"),
    ext_modules=ext_modules,
    cmdclass=cmdclass,
    classifiers=[
        "Development Status :: 3 - Alpha",
        "Intended Audience :: Developers",
        "Intended Audience :: Science/Research",
        "License :: OSI Approved :: MIT License",
        "Operating System :: OS Independent",
        "Programming Language :: Python :: 3",
        "Programming Language :: Python :: 3.8",
        "Programming Language :: Python :: 3.9",
        "Programming Language :: Python :: 3.10",
        "Programming Language :: Python :: 3.11",
        "Topic :: Scientific/Engineering :: Image Processing",
        "Topic :: Scientific/Engineering :: Artificial Intelligence",
    ],
    python_requires=">=3.8",
    install_requires=[
        "torch>=1.9",
        "torchvision",
        "compressai>=1.1",
        "pillow",
    ],
    extras_require={
        "dev": [
            "pytest>=6.0",
            "pytest-cov",
            "black",
            "isort",
            "flake8",
        ],
    },
)
