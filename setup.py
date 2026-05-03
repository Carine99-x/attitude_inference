from setuptools import find_packages, setup

package_name = 'attitude_inference'

setup(
    name=package_name,
    version='0.0.1',
    packages=find_packages(exclude=['test']),
    data_files=[
        ('share/ament_index/resource_index/packages',
            ['resource/' + package_name]),
        ('share/' + package_name, ['package.xml']),
        ('share/' + package_name + '/models', [
            'models/phase1_shallow.pth',
            'models/phase1_medium.pth',
            'models/phase1_deep.pth',
            'models/scaler.pkl',
        ]),
    ],
    install_requires=['setuptools'],
    zip_safe=True,
    maintainer='catherine',
    maintainer_email='todo@todo.todo',
    description='ROS2 pipeline for inferring agent latent attitude from behavioral signals',
    license='MIT',
    extras_require={
        'test': [
            'pytest',
        ],
    },
    entry_points={
        'console_scripts': [
            'simulator  = attitude_inference.simulator:main',
            'inference  = attitude_inference.inference_node:main',
            'diagnostic = attitude_inference.diagnostic_node:main',
        ],
    },
)