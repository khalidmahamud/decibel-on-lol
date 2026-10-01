"""Setup script for DDA-LFNet."""

from setuptools import find_packages, setup

with open("README.md", encoding="utf-8") as fh:
    long_description = fh.read()

setup(
    name="ddalfnet",
    version="2.0.0",
    author="Khalid Bin Mahamud Bhuiya",
    description="DDA-LFNet: distribution alignment in a decoupled luminance-frequency space for low-light image enhancement",
    long_description=long_description,
    long_description_content_type="text/markdown",
    url="https://github.com/khalidmahamud/DDA-LFNet-v2",
    packages=find_packages(exclude=("tests", "audit", "scripts")),
    python_requires=">=3.9",
    install_requires=[
        "torch>=2.1",
        "torchvision>=0.16",
        "numpy>=1.24",
        "Pillow>=9.0",
        "tqdm>=4.60",
        "pyyaml>=6.0",
        "lpips>=0.1.4",
        "scikit-image>=0.21",
    ],
    extras_require={"nr-metrics": ["pyiqa>=0.1.10"], "dev": ["pytest>=7.0"]},
    classifiers=[
        "Intended Audience :: Science/Research",
        "License :: OSI Approved :: MIT License",
        "Programming Language :: Python :: 3",
        "Topic :: Scientific/Engineering :: Image Processing",
    ],
)
