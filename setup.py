from setuptools import setup

setup(
    name="k1_race",
    version="0.1.0",
    packages=["k1_race"],
    package_data={"k1_race": ["panel.html"]},
    data_files=[
        ("share/ament_index/resource_index/packages", ["resource/k1_race"]),
        ("share/k1_race", ["package.xml"]),
        ("share/k1_race/config", ["config/robot.json"]),
    ],
    install_requires=["setuptools"],
    entry_points={"console_scripts": ["race = k1_race.ros_node:main", "localizer = k1_race.localizer_node:main",
                                      "lidar = k1_race.lidar_node:main"]},
)
