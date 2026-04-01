from setuptools import setup, find_packages

setup(
    name="ogrpo",
    version="0.1.0",
    description="Streaming Orthogonal Projection for Lifelong RLVR",
    long_description=open("README.md").read(),
    long_description_content_type="text/markdown",
    author="Your Name",
    python_requires=">=3.9",
    package_dir={"": "src"},
    packages=find_packages(where="src"),
    install_requires=[
        "torch>=2.0.0",
        "transformers>=4.40.0",
        "accelerate>=0.29.0",
        "peft>=0.10.0",
        "trl>=0.8.6",
        "datasets>=2.18.0",
        "bitsandbytes>=0.43.0",
        "pyyaml>=6.0",
    ],
    extras_require={
        "dev": ["pytest>=7.4.0", "wandb>=0.16.0"],
    },
    classifiers=[
        "Programming Language :: Python :: 3",
        "License :: OSI Approved :: MIT License",
        "Topic :: Scientific/Engineering :: Artificial Intelligence",
    ],
)
