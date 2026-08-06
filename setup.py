from setuptools import setup, find_packages

setup(
    name="cellmem",
    version="0.1.0",
    description="CellMem: Memory-Guided Adaptive Spatiotemporal Forecasting for Cellular Traffic",
    packages=find_packages(),
    python_requires=">=3.8",
    install_requires=[
        "torch>=1.12",
        "numpy>=1.21",
        "pandas>=1.3",
        "h5py>=3.6",
        "PyYAML>=5.4",
        "tqdm>=4.62",
        "scikit-learn>=1.0",
    ],
)
