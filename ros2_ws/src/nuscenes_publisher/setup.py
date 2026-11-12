from setuptools import find_packages, setup

package_name = "nuscenes_publisher"

setup(
    name=package_name,
    version="0.1.0",
    packages=find_packages(exclude=["test"]),
    data_files=[
        ("share/ament_index/resource_index/packages", [f"resource/{package_name}"]),
        (f"share/{package_name}", ["package.xml"]),
    ],
    install_requires=["setuptools", "numpy"],
    zip_safe=True,
    maintainer="Quoc Dung Lam",
    maintainer_email="ros2-lead@cmpe249.local",
    description="Publishes nuScenes-mini LIDAR_TOP PointCloud2 messages and a static lidar_top TF.",
    license="MIT",
    tests_require=["pytest"],
    entry_points={
        "console_scripts": [
            "nuscenes_publisher = nuscenes_publisher.publisher_node:main",
        ],
    },
)
