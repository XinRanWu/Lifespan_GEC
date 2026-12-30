#!/usr/bin/env python3
"""
Unified build script for Hopf oscillator C++ extension
"""

import os
import sys
import glob
import shutil
import numpy
import platform
import subprocess
from distutils.core import setup, Extension


def find_project_root():
    """Find the project root directory"""
    current = os.path.abspath(os.getcwd())

    # Check if we're already in the project root (has cpp/ directory)
    if os.path.exists(os.path.join(current, "cpp")):
        return current

    # Check if we're in the cpp directory
    if os.path.basename(current) == "cpp" and os.path.exists("../data"):
        return os.path.dirname(current)

    # Search upwards for project root
    while current != os.path.dirname(current):
        if os.path.exists(os.path.join(current, "cpp")) and os.path.exists(
            os.path.join(current, "data")
        ):
            return current
        current = os.path.dirname(current)

    # If not found, assume current directory
    return os.path.abspath(os.getcwd())


def find_eigen():
    """Find Eigen include directory, including local installation"""
    paths = []

    # Get project root
    project_root = find_project_root()

    # Check local Eigen installation first (expanded search)
    local_eigen_paths = [
        os.path.join(project_root, "cpp", "external", "eigen"),
        os.path.join(project_root, "cpp", "Eigen"),  # User's location
        os.path.join(project_root, "cpp", "eigen"),  # Alternative
        os.path.join(project_root, "external", "eigen"),
        os.path.join(project_root, "Eigen"),
    ]

    for path in local_eigen_paths:
        eigen_header = os.path.join(path, "Eigen", "Dense")
        if os.path.exists(eigen_header):
            print(f"✅ Found local Eigen at: {path}")
            return path
        else:
            # Debug: show what we're looking for
            if os.path.exists(path):
                print(f"⚠️  Directory exists but missing Eigen/Dense: {path}")
                # List contents for debugging
                try:
                    contents = os.listdir(path)
                    print(
                        f"   Contents: {contents[:5]}..."
                    )  # Show first 5 items
                except Exception:
                    pass

    # System installations
    if platform.system() == "Darwin":
        try:
            brew_prefix = subprocess.check_output(
                ["brew", "--prefix"], text=True
            ).strip()
            paths.append(f"{brew_prefix}/include/eigen3")
        except Exception:
            pass
        paths.extend(
            ["/opt/homebrew/include/eigen3", "/usr/local/include/eigen3"]
        )
    elif platform.system() == "Linux":
        paths.extend(["/usr/include/eigen3", "/usr/local/include/eigen3"])
    elif platform.system() == "Windows":
        paths.extend(
            [
                "C:/vcpkg/installed/x64-windows/include/eigen3",
                "C:/eigen3/include",
            ]
        )

    for path in paths:
        if os.path.exists(os.path.join(path, "Eigen", "Dense")):
            print(f"✅ Found system Eigen at: {path}")
            return path

    raise RuntimeError(
        "Eigen not found. Options:\n"
        "1. Install system-wide: brew install eigen (macOS) or sudo apt "
        "install libeigen3-dev (Linux)\n"
        "2. Download Eigen headers to cpp/Eigen/ "
        "(ensure cpp/Eigen/Eigen/Dense exists)\n"
        "3. Run the setup script which will handle this automatically"
    )


def get_compile_args():
    """Platform-specific compile arguments"""
    args = ["-std=c++14", "-O3", "-DNDEBUG", "-funroll-loops"]

    if platform.system() == "Darwin":
        args.extend(
            [
                "-stdlib=libc++",
                "-mmacosx-version-min=10.9",
                "-march=native",
                "-ffast-math",
            ]
        )
    elif platform.system() == "Linux":
        args.extend(["-march=native", "-mtune=native", "-ffast-math"])
    elif platform.system() == "Windows":
        args.extend(["/O2", "/arch:AVX2"])

    return args


def clean_build():
    """Clean previous build artifacts"""
    project_root = find_project_root()

    patterns = [
        "*.so",
        "*.dylib",
        "*.pyd",
        "build/",
        "__pycache__/",
        "cpp/__pycache__/",
        "python/__pycache__/",
    ]
    removed = []

    # Clean in project root
    original_dir = os.getcwd()
    os.chdir(project_root)

    try:
        for pattern in patterns:
            if pattern.endswith("/") and os.path.exists(pattern):
                shutil.rmtree(pattern)
                removed.append(pattern)
            else:
                for file in glob.glob(pattern):
                    os.remove(file)
                    removed.append(file)
    finally:
        os.chdir(original_dir)

    if removed:
        print(f"🧹 Cleaned: {', '.join(removed)}")


def check_dependencies():
    """Check essential dependencies"""
    try:
        import numpy

        print(f"✓ Python {sys.version.split()[0]}, NumPy {numpy.__version__}")
    except ImportError:
        print("✗ NumPy not found. Install with: pip install numpy")
        return False

    # Check optional packages
    optional = {
        "scipy": "scipy",
        "torch": "torch",
        "matplotlib": "matplotlib",
        "mat73": "mat73",
    }
    missing = []
    for package, pip_name in optional.items():
        try:
            __import__(package)
        except ImportError:
            missing.append(pip_name)

    if missing:
        print(f"⚠️  Optional packages missing: {', '.join(missing)}")
        print(f"   Install with: pip install {' '.join(missing)}")

    return True


def test_import():
    """Test basic functionality"""
    try:
        import hopf
        import numpy as np

        result = hopf.simulate(
            np.eye(3, dtype=np.float64) * 0.001,
            np.array([0.05, 0.06, 0.07], dtype=np.float64),
            5,
            0.72,
            0.001,
            -0.02,
            1,
        )

        if result.shape == (3, 5):
            print("✓ Import and basic functionality test passed!")
            return True
        else:
            print(f"✗ Unexpected output shape: {result.shape}")
            return False

    except Exception as e:
        print(f"✗ Test failed: {e}")
        return False


def main():
    """Build process"""
    print("🚀 Building Hopf C++ Extension")
    print("=" * 50)

    # Find project structure
    project_root = find_project_root()
    cpp_dir = os.path.join(project_root, "cpp")

    print(f"📁 Project root: {project_root}")
    print(f"📁 C++ source: {cpp_dir}")

    # Check if cpp directory exists
    if not os.path.exists(cpp_dir):
        print(f"❌ C++ directory not found: {cpp_dir}")
        print(
            "   Make sure you have the correct folder structure with "
            "cpp/ directory"
        )
        return False

    # Check for source files
    interface_file = os.path.join(cpp_dir, "hopf_python_interface.cpp")
    if not os.path.exists(interface_file):
        print(f"❌ Source file not found: {interface_file}")
        return False

    # Check dependencies
    if not check_dependencies():
        return False

    # Find Eigen
    try:
        eigen_include = find_eigen()
        print(f"✓ Found Eigen at: {eigen_include}")
    except RuntimeError as e:
        print(f"✗ {e}")
        return False

    # Clean previous builds
    clean_build()

    # Build extension
    print("🔨 Building...")

    # Change to project root for build
    original_dir = os.getcwd()
    os.chdir(project_root)

    try:
        hopf_extension = Extension(
            "hopf",
            sources=[os.path.join("cpp", "hopf_python_interface.cpp")],
            language="c++",
            include_dirs=[numpy.get_include(), cpp_dir, eigen_include],
            extra_compile_args=get_compile_args(),
            extra_link_args=(
                ["-stdlib=libc++"] if platform.system() == "Darwin" else []
            ),
        )

        setup(
            name="HopfOscillator",
            version="1.0",
            description="High-performance Hopf oscillator",
            ext_modules=[hopf_extension],
            author="Hopf Team",
            python_requires=">=3.6",
            script_args=["build_ext", "--inplace"],
        )

        print("✓ Build completed!")

    except Exception as e:
        print(f"✗ Build failed: {e}")
        return False
    finally:
        os.chdir(original_dir)

    # Copy module to python directory for testing
    os.chdir(project_root)
    try:
        built_modules = glob.glob("hopf.*")
        if built_modules:
            python_dir = os.path.join(project_root, "python")
            if os.path.exists(python_dir):
                for module in built_modules:
                    shutil.copy2(module, python_dir)
                    print(f"✓ Copied {module} to python/ directory")
    except Exception as e:
        print(f"⚠️  Warning: Could not copy module to python/ directory: {e}")
    finally:
        os.chdir(original_dir)

    # Test import from project root
    os.chdir(project_root)
    try:
        # Add project root to Python path for testing
        if project_root not in sys.path:
            sys.path.insert(0, project_root)

        if not test_import():
            print("\n❌ Testing failed!")
            return False
    finally:
        os.chdir(original_dir)

    # Success
    print("\n🎉 SUCCESS!")
    print("Extension built successfully in project root")
    print("Test with:")
    print(f"  cd {project_root}")
    print("  python python/test_hopf.py --sim-only")
    print("  python python/test_hopf.py --opt-only")

    return True


if __name__ == "__main__":
    success = main()
    sys.exit(0 if success else 1)
