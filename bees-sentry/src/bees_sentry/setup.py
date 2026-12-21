from setuptools import setup

package_name = "bees_sentry"

setup(
    name=package_name,
    version="1.0.0",
    packages=[package_name],
    data_files=[
        ("share/ament_index/resource_index/packages", ["resource/" + package_name]),
        ("share/" + package_name, ["package.xml"]),
        ("share/" + package_name + "/launch", ["launch/bees_sentry.launch.py"]),
    ],
    install_requires=["setuptools"],
    zip_safe=True,
    maintainer="Vamshikrishna Gadde",
    maintainer_email="vgadde5@asu.edu",
    description="Decentralized sentry ring: spacing and recovery in Gazebo",
    license="MIT",
    entry_points={"console_scripts": ["sentry_node = bees_sentry.sentry_node:main"]},
)
