import setuptools

with open("README.md", "r") as fh:
    long_description = fh.read()

with open("requirements.txt", "r") as fp:
    install_requires = [
        pkg.strip() for pkg in fp if pkg.strip() and not pkg.strip().startswith("#")
    ]

setuptools.setup(
    name="deepof",
    version="0.9.1",  # = deepof.config.DEEPOF_VERSION
    author="Lucas Miranda",
    author_email="lucas_miranda@psych.mpg.de",
    description="A suite for postprocessing time-series extracted from videos of freely moving rodents using DeepLabCut and SLEAP",
    long_description=long_description,
    long_description_content_type="text/markdown",
    url="https://gitlab.mpcdf.mpg.de/lucasmir/deepof/",
    packages=setuptools.find_packages(
        exclude=["*.tests", "*.tests.*", "tests.*", "tests"]
    ),
    classifiers=[
        "Programming Language :: Python :: 3",
        "Development Status :: 5 - Production/Stable",
        "Intended Audience :: Science/Research",
    ],
    python_requires=">=3.9,<3.12",
    platforms="Platform independent",
    license="MIT",
    include_package_data=True,
    install_requires=install_requires,
)
