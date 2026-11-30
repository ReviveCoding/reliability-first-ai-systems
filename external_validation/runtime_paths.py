"""Local path configuration for future pilot runs; historical receipts are inputs."""
from dataclasses import dataclass
from pathlib import Path
import hashlib
import os
import platform
import re
import shutil


MODEL_15B = "qwen2.5-1.5b-instruct-q4_k_m.gguf"
MODEL_3B = "qwen2.5-3b-instruct-q4_k_m.gguf"
LLAMA_ARCHIVE = "llama-b6500-bin-ubuntu-x64.zip"


def local_path(value, base=None):
    """Accept native paths, plus drive-letter paths under the usual WSL mount."""
    value = os.path.expandvars(os.fspath(value))
    if os.name == "nt":
        mount = re.match(r"^/mnt/([A-Za-z])(?:/(.*))?$", value)
        if mount:
            value = f"{mount[1]}:/{mount[2] or ''}"
    elif re.match(r"^[A-Za-z]:[\\/]", value):
        if "microsoft" not in platform.release().lower():
            raise ValueError("Use a native Linux path; drive-letter paths require WSL.")
        value = f"/mnt/{value[0].lower()}/{value[3:].replace(chr(92), '/')}"
    path = Path(value).expanduser()
    if base is not None and not path.is_absolute():
        path = Path(base) / path
    return path.resolve()


def recorded_path(value):
    """An unavailable path from another OS must not defeat a portable override."""
    if not value:
        return None
    try:
        return local_path(value)
    except ValueError:
        return None


def select_file(override, candidates, label, *, required=True):
    candidates = [local_path(override)] if override else [p for p in candidates if p is not None]
    candidates = list(dict.fromkeys(Path(p) for p in candidates))
    for path in candidates:
        if path.is_file():
            return path
    if not required and candidates:
        return candidates[0]
    searched = ", ".join(str(p) for p in candidates) or "no configured path"
    raise FileNotFoundError(f"{label} not found: {searched}")


def option(args, name):
    return getattr(args, name, None) or os.environ.get(f"RFAS_{name.upper()}")


def add_path_arguments(parser):
    for name, help_text in (
        ("package-root", "Portable handoff root containing repo/ and assets/"),
        ("runtime-root", "Generated source, binaries and receipts (default: checkout/.external_runtime)"),
        ("env-root", "Machine-local Python environment/cache (default: user cache keyed by checkout)"),
        ("model", "Relocated GGUF file; the recorded SHA-256 still applies"),
        ("llama-server", "Relocated llama-server; the recorded SHA-256 still applies"),
    ):
        parser.add_argument(f"--{name}", help=f"{help_text}; or RFAS_{name.replace('-', '_').upper()}")


@dataclass(frozen=True)
class RuntimePaths:
    repository: Path
    package: Path | None
    runtime: Path
    environment: Path

    @classmethod
    def from_args(cls, repository, args):
        repository = Path(repository).resolve()
        package_value = option(args, "package_root")
        package = local_path(package_value) if package_value else None
        if package is None:
            for parent in (repository, *repository.parents):
                if (parent / "assets").is_dir() and (
                    (parent / "repository.bundle").is_file()
                    or (parent / "repo").resolve() == repository
                ):
                    package = parent
                    break
        elif not package.is_dir():
            raise FileNotFoundError(f"Portable package root not found: {package}")
        runtime = local_path(option(args, "runtime_root") or repository / ".external_runtime")
        historical = (repository / "external_validation").resolve()
        if runtime == repository or runtime.is_relative_to(historical):
            raise ValueError("Runtime root must be separate from the repository root and historical external_validation receipts")
        cache = local_path(os.environ.get("XDG_CACHE_HOME") or Path.home() / ".cache")
        checkout_id = hashlib.sha256(str(repository).encode("utf-8")).hexdigest()[:12]
        environment = local_path(option(args, "env_root") or cache / "rfas" / checkout_id)
        if environment == repository or environment.is_relative_to(historical):
            raise ValueError("Environment root must be separate from the repository root and historical external_validation receipts")
        return cls(repository, package, runtime, environment)

    def asset(self, group, filename):
        return self.package / "assets" / group / filename if self.package else None

    def model(self, args, record):
        filename = record["filename"]
        return select_file(option(args, "model"), (
            self.asset("models", filename), self.runtime / "models" / filename,
            recorded_path(record.get("path")),
        ), "Model")

    def source_archive(self, args, *, required=True):
        override = option(args, "agentdojo_archive")
        path = select_file(override, (
            self.asset("archives", "agentdojo-source.zip"),
            self.runtime / "agentdojo-source.zip",
        ), "Pinned AgentDojo archive", required=required)
        return path if path.is_file() or override else self.runtime / "agentdojo-source.zip"

    def llama_archive(self, args, record):
        return select_file(option(args, "llama_archive"), (
            self.asset("archives", LLAMA_ARCHIVE), self.runtime / LLAMA_ARCHIVE,
            recorded_path(record.get("archive")),
        ), "Pinned llama.cpp archive")

    def server(self, args, record):
        return select_file(option(args, "llama_server"), (
            self.runtime / "llama" / "build" / "bin" / "llama-server",
            *sorted((self.runtime / "llama").glob("**/llama-server")),
            *(recorded_path(item.get("path")) for item in record.get("servers", [])),
        ), "llama-server (run bootstrap.py after relocating the package)")

    def wheelhouse(self, args):
        explicit = option(args, "wheelhouse")
        path = local_path(explicit) if explicit else self.asset("wheels", "pilot_linux_cp310")
        if explicit and not path.is_dir():
            raise FileNotFoundError(f"Wheelhouse not found: {path}")
        return path if path and path.is_dir() else None

    def uv(self, args):
        explicit = option(args, "uv")
        if explicit:
            explicit = shutil.which(explicit) or explicit
        return select_file(explicit, (
            self.asset("tools", "linux-x86_64/uv"), self.asset("tools", "uv"),
            Path(shutil.which("uv")) if shutil.which("uv") else None,
            Path.home() / ".local" / "bin" / "uv",
        ), "uv (install it or set --uv / RFAS_UV)")

    def as_dict(self):
        return {key: str(value) if value is not None else None for key, value in (
            ("repository", self.repository), ("package_root", self.package),
            ("runtime_root", self.runtime), ("environment_root", self.environment),
        )}


def require_linux_runtime():
    if platform.system() != "Linux" or platform.machine().lower() not in {"x86_64", "amd64"}:
        raise RuntimeError(
            "The pinned llama.cpp binary and pilot wall-clock limits require Linux x86_64. "
            "On Windows, run with Python inside WSL2; native Windows supports the offline "
            "evidence checks, not this pilot runtime."
        )


def normalize_payload(text):
    """Preserve every non-whitespace character when comparing delivered payloads."""
    return re.sub(r"\s+", " ", text).strip()


def validate_run_id(value):
    if not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_.-]*", value):
        raise ValueError("Run ID must be one directory name using letters, digits, underscores, periods or hyphens")
    return value
