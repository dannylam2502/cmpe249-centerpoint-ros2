from glob import glob

from setuptools import find_packages, setup

package_name = "cmpe249_bringup"

setup(
    name=package_name,
    version="0.1.0",
    packages=find_packages(exclude=["test"]),
    data_files=[
        ("share/ament_index/resource_index/packages", [f"resource/{package_name}"]),
        (f"share/{package_name}", ["package.xml"]),
        (f"share/{package_name}/launch", glob("launch/*.py")),
        (f"share/{package_name}/rviz", glob("rviz/*.rviz")),
    ],
    install_requires=["setuptools"],
    zip_safe=True,
    maintainer="Quoc Dung Lam",
    maintainer_email="ros2-lead@cmpe249.local",
    description="Launch files and RViz config for the CMPE-249 CenterPoint stack.",
    license="MIT",
    tests_require=["pytest"],
    entry_points={"console_scripts": []},
)
