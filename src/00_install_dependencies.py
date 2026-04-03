import os
import subprocess
import sys

def synchronize_dependencies():
    """
    Production-grade dependency installer.
    Bypasses Jupyter '!pip' syntax for cross-environment compatibility
    (local IDEs, Google Colab, Kaggle kernels).
    """
    # Core packages (always needed)
    core_packages = [
        "kagglehub",
        "plotly",
        "seaborn",
        "matplotlib",
        "einops",       # tensor reshaping for advanced architecture blocks
        "ml_collections", # config management for RhoFold
    ]

    # RhoFold+ and its dependencies (pre-trained RNA folding model)
    # Source: https://github.com/ml4bio/RhoFold
    # NOTE: 'rhofold' is NOT on PyPI. Must install from GitHub.
    rhofold_packages = [
        "huggingface_hub",  # for weight downloading/caching
        "git+https://github.com/ml4bio/RhoFold.git",  # rhofold from source
    ]

    all_packages = core_packages + rhofold_packages

    print("Installing core dependencies...")
    failed = []
    for pkg in core_packages:
        try:
            subprocess.check_call(
                [sys.executable, "-m", "pip", "install", "-q", pkg],
                stderr=subprocess.DEVNULL
            )
        except subprocess.CalledProcessError:
            failed.append(pkg)

    if failed:
        print(f"Warning: Core install failures: {failed}")
    else:
        print(f"Core packages installed ({len(core_packages)}).")

    # RhoFold: optional, expected to fail on Kaggle (no internet during scoring)
    # Try local Kaggle dataset path first, then git as fallback
    print("\nAttempting RhoFold+ install (optional)...")
    rhofold_installed = False

    # 1. Check if already importable (pre-installed in Docker image)
    try:
        import rhofold
        rhofold_installed = True
        print("  [ok] rhofold already available")
    except ImportError:
        pass

    # 2. Try installing from a Kaggle dataset mount (offline-safe)
    if not rhofold_installed:
        kaggle_rhofold_paths = [
            '/kaggle/input/rhofold-package',
            '/kaggle/input/rhofold',
        ]
        for rp in kaggle_rhofold_paths:
            if os.path.isdir(rp):
                try:
                    subprocess.check_call(
                        [sys.executable, "-m", "pip", "install", "-q", rp],
                        stderr=subprocess.DEVNULL
                    )
                    rhofold_installed = True
                    print(f"  [ok] rhofold installed from Kaggle dataset: {rp}")
                    break
                except subprocess.CalledProcessError:
                    pass

    # 3. Try git install (requires internet -- works on Colab/local, fails on Kaggle scoring)
    if not rhofold_installed:
        for pkg in rhofold_packages:
            try:
                subprocess.check_call(
                    [sys.executable, "-m", "pip", "install", "-q", pkg],
                    stderr=subprocess.DEVNULL
                )
            except subprocess.CalledProcessError:
                pass
        try:
            import rhofold
            rhofold_installed = True
            print("  [ok] rhofold installed from source")
        except ImportError:
            print("  [skip] rhofold not available (no internet or package not found)")
            print("         This is EXPECTED on Kaggle. Templates will handle scoring.")

    # Verify critical imports
    critical = ['torch', 'numpy', 'pandas', 'matplotlib']
    for pkg in critical:
        try:
            __import__(pkg)
            print(f"  [ok] {pkg}")
        except ImportError:
            print(f"  [FAIL] {pkg} -- critical dependency missing")

if __name__ == '__main__':
    synchronize_dependencies()
