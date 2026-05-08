from pathlib import Path
import platform
import shutil
import subprocess

try:
    import tomllib
except ModuleNotFoundError:  # Python < 3.11
    import tomli as tomllib


def _find_repo_root(start: Path) -> Path:
    for parent in [start] + list(start.parents):
        if (parent / "pyproject.toml").exists():
            return parent
    raise FileNotFoundError("Could not find pyproject.toml from interface path.")


def _load_cpp_config(repo_root: Path) -> dict:
    config_path = repo_root / "pyproject.toml"
    with config_path.open("rb") as handle:
        data = tomllib.load(handle)
    return data.get("tool", {}).get("lagat", {}).get("cpp", {})


def resolve_cpp_lib_path(
    start: Path,
    interface_key: str,
    default_interface_dir: str,
    lib_filename: str,
) -> Path:
    repo_root = _find_repo_root(start)
    cfg = _load_cpp_config(repo_root)
    build_root = Path(cfg.get("build_root", "build"))
    normalized_key = interface_key.replace("-", "_")
    interface_dir = Path(
        cfg.get(f"interface_{normalized_key}_dir", default_interface_dir)
    )
    return repo_root / build_root / interface_dir / lib_filename


def _multistep_pibt_lib_filename() -> str:
    if platform.system() == "Darwin":
        return "libmultistep_pibt.dylib"
    if platform.system() == "Linux":
        return "libmultistep_pibt.so"
    raise RuntimeError("Unsupported OS")


def resolve_multistep_pibt_lib_path(start: Path) -> Path:
    return resolve_cpp_lib_path(
        start,
        "multistep-pibt",
        "interface-multistep-pibt",
        _multistep_pibt_lib_filename(),
    )


def _compiler_command() -> str:
    compiler = shutil.which("c++") or shutil.which("g++") or shutil.which("clang++")
    if compiler is None:
        raise RuntimeError(
            "C++ interface library is missing and neither `cmake` nor a C++17 "
            "compiler (`c++`, `g++`, `clang++`) is available."
        )
    return compiler


def _run_direct_compile_multistep_pibt(repo_root: Path, lib_path: Path) -> None:
    interface_dir = repo_root / "src" / "lagat" / "interfaces" / "multistep_pibt"
    planner_dir = repo_root / "cpp_planners" / "multistep_pibt"
    common_dir = repo_root / "cpp_planners" / "agv_common"
    sources = [
        interface_dir / "main.cpp",
        planner_dir / "src" / "solver.cpp",
        common_dir / "src" / "parsing.cpp",
        common_dir / "src" / "transition.cpp",
        common_dir / "src" / "validation.cpp",
        common_dir / "src" / "serialization.cpp",
    ]
    missing = [str(path) for path in sources if not path.exists()]
    if missing:
        raise RuntimeError(
            "Automatic direct C++ build failed because required sources are missing: "
            + ", ".join(missing)
        )

    lib_path.parent.mkdir(parents=True, exist_ok=True)
    shared_flag = "-dynamiclib" if platform.system() == "Darwin" else "-shared"
    command = [
        _compiler_command(),
        "-std=c++17",
        "-O3",
        "-DNDEBUG",
        "-fPIC",
        shared_flag,
        "-o",
        str(lib_path),
        *[str(source) for source in sources],
        "-I",
        str(interface_dir),
        "-I",
        str(planner_dir / "include"),
        "-I",
        str(common_dir / "include"),
    ]
    result = subprocess.run(
        command,
        cwd=repo_root,
        capture_output=True,
        text=True,
    )
    if result.returncode != 0:
        raise RuntimeError(
            "Automatic direct C++ build failed while running "
            f"`{' '.join(command)}`.\nSTDOUT:\n{result.stdout}\nSTDERR:\n{result.stderr}"
        )


def _run_direct_compile_lacam3_oriented(repo_root: Path, lib_path: Path) -> None:
    interface_dir = repo_root / "src" / "lagat" / "interfaces" / "lacam3_oriented"
    planner_dir = repo_root / "cpp_planners" / "lacam3" / "lacam3"
    sources = [
        interface_dir / "main.cpp",
        *sorted((planner_dir / "src").glob("*.cpp")),
    ]
    missing = [str(path) for path in sources if not path.exists()]
    if missing:
        raise RuntimeError(
            "Automatic direct C++ build failed because required sources are missing: "
            + ", ".join(missing)
        )

    lib_path.parent.mkdir(parents=True, exist_ok=True)
    shared_flag = "-dynamiclib" if platform.system() == "Darwin" else "-shared"
    command = [
        _compiler_command(),
        "-std=c++17",
        "-O3",
        "-DNDEBUG",
        "-fPIC",
        "-pthread",
        shared_flag,
        "-o",
        str(lib_path),
        *[str(source) for source in sources],
        "-I",
        str(planner_dir / "include"),
    ]
    result = subprocess.run(
        command,
        cwd=repo_root,
        capture_output=True,
        text=True,
    )
    if result.returncode != 0:
        raise RuntimeError(
            "Automatic direct C++ build failed while running "
            f"`{' '.join(command)}`.\nSTDOUT:\n{result.stdout}\nSTDERR:\n{result.stderr}"
        )


def ensure_lib_exists(lib_path: Path, interface_key: str) -> None:
    if lib_path.exists():
        return
    repo_root = _find_repo_root(lib_path)
    if interface_key == "multistep-pibt" and shutil.which("cmake") is None:
        _run_direct_compile_multistep_pibt(repo_root, lib_path)
        if lib_path.exists():
            return
    if interface_key == "lacam3-oriented" and shutil.which("cmake") is None:
        _run_direct_compile_lacam3_oriented(repo_root, lib_path)
        if lib_path.exists():
            return
    script = repo_root / "scripts/build_cpp.sh"
    subprocess.run([str(script), f"--{interface_key}"], check=True, cwd=repo_root)
    if lib_path.exists():
        return
    preset = f"interface-{interface_key}"
    raise RuntimeError(
        "C++ interface library not found at "
        f"{lib_path}. Auto-build failed. Try `{script} --{interface_key}` "
        "or "
        f"`cmake -S src/lagat/interfaces/{interface_key} --preset {preset} "
        f"&& cmake --build --preset {preset}`."
    )
