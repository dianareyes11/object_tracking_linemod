from glob import glob
import os
from setuptools import find_packages, setup

package_name = 'object_tracking_linemod'

setup(
    name=package_name,
    version='0.0.0',
    packages=find_packages(exclude=['test']),
    data_files=[
        ('share/ament_index/resource_index/packages',
            ['resource/' + package_name]),
        ('share/' + package_name, ['package.xml']),
        (os.path.join('share', package_name, 'launch'), glob('launch/*.py')),
        (os.path.join('share', package_name, 'config'), glob('config/*.yaml')),
    ],
    install_requires=['setuptools'],
    zip_safe=True,
    maintainer='diana',
    maintainer_email='reyesd0411@gmail.com',
    description='TODO: Package description',
    license='TODO: License declaration',
    extras_require={
        'test': [
            'pytest',
        ],
    },
    entry_points={
        'console_scripts': [
            'linemod_tracker_node = object_tracking_linemod.linemod_tracker_node:main',
            'linemod_template_recorder = object_tracking_linemod.linemod_template_recorder_node:main',
            'linemod_matcher = object_tracking_linemod.linemod_matcher_node:main',
        ],
    },
)
