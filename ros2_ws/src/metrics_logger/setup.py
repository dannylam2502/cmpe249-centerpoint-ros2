from setuptools import find_packages, setup

package_name = "metrics_logger"

setup(
    name=package_name,
    version="0.1.0",
    packages=find_packages(exclude=["test"]),
    data_files=[
        ("share/ament_index/resource_index/packages", [f"resource/{package_name}"]),
        (f"share/{package_name}", ["package.xml"]),
    ],
    install_requires=["setuptools"],
    zip_safe=True,
    maintainer="Quoc Dung Lam",
    maintainer_email="ros2-lead@cmpe249.local",
    description="Sidecar that records /perception/metrics and resource samples as JSONL.",
    license="MIT",
    tests_require=["pytest"],
    entry_points={
        "console_scripts": [
            "metrics_logger = metrics_logger.logger_node:main",
        ],
    },
)
