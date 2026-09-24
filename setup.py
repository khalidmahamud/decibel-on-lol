"""Setup script for FreqGAN."""

from setuptools import setup, find_packages

with open("README.md", "r", encoding="utf-8") as fh:
    long_description = fh.read()

setup(
    name="freqgan",
    version="1.0.0",
    author="FreqGAN Authors",
    description="Frequency-Aware GAN for Low-Light Image Enhancement",
    long_description=long_description,
    long_description_content_type="text/markdown",
    url="https://github.com/username/FreqGAN",
    packages=find_packages(),
    classifiers=[
        "Development Status :: 4 - Beta",
        "Intended Audience :: Science/Research",
        "License :: OSI Approved :: MIT License",
        "Operating System :: OS Independent",
        "Programming Language :: Python :: 3",
        "Programming Language :: Python :: 3.8",
        "Programming Language :: Python :: 3.9",
        "Programming Language :: Python :: 3.10",
        "Topic :: Scientific/Engineering :: Artificial Intelligence",
        "Topic :: Scientific/Engineering :: Image Processing",
    ],
    python_requires=">=3.8",
    install_requires=[
        "torch>=1.10.0",
        "torchvision>=0.11.0",
        "numpy>=1.21.0",
        "Pillow>=8.0.0",
        "tqdm>=4.60.0",
        "pyyaml>=5.4.0",
        "lpips>=0.1.4",
        "pyiqa>=0.1.0",
    ],
    extras_require={
        "dev": [
            "pytest",
            "flake8",
            "black",
        ],
    },
)
