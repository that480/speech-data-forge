from setuptools import setup, find_packages

setup(
    name="speechforge",
    version="0.1.0",
    packages=find_packages(),
    python_requires=">=3.8",
    install_requires=[
        "torch>=2.0.0",
        "torchaudio>=2.0.0",
        "numpy",
        "scipy",
        "soundfile",
        "librosa",
        "pyyaml",
        "tqdm",
    ],
    entry_points={
        "console_scripts": [
            "speechforge=speechforge.cli:main",
        ],
    },
)
