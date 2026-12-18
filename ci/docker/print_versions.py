import shutil
import subprocess
from importlib.metadata import PackageNotFoundError, version

if shutil.which('nvcc'):
    subprocess.run(['nvcc', '--version'], check=True)

for package in ('torch', 'torchvision', 'd2lbook'):
    print(f'{package} version: {version(package)}')

# Only the notebook image includes chapter-specific dependencies.
for package in ('gym', 'gpytorch', 'syne-tune'):
    try:
        print(f'{package} version: {version(package)}')
    except PackageNotFoundError:
        print(f'{package} not installed')
