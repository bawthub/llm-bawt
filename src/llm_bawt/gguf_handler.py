import importlib.util
import pathlib

from rich.console import Console

from .utils.config import Config

console = Console()

def gguf_cache_path(repo_id: str, filename: str, config: Config) -> pathlib.Path:
    """Where a GGUF file is kept once downloaded; it may not be there yet."""
    return pathlib.Path(config.MODEL_CACHE_DIR).expanduser() / repo_id / filename


def get_or_download_gguf_model(repo_id: str, filename: str, config: Config) -> str | None:
    """Get path to GGUF model, downloading if needed.
    
    Returns the local file path, or None if download failed.
    """
    local_model_path = gguf_cache_path(repo_id, filename, config)
    
    if local_model_path.is_file():
        return str(local_model_path)
    
    # Need to download
    if importlib.util.find_spec("huggingface_hub") is None:
        console.print("[bold red]Error:[/bold red] `huggingface-hub` required for download but not found.")
        return None
    
    from huggingface_hub import hf_hub_download
    
    console.print(f"Downloading '[yellow]{filename}[/yellow]' from {repo_id}...")
    model_repo_cache_dir = gguf_cache_path(repo_id, "", config)
    model_repo_cache_dir.mkdir(parents=True, exist_ok=True)
    
    try:
        downloaded_path = hf_hub_download(
            repo_id=repo_id,
            filename=filename,
            local_dir=str(model_repo_cache_dir),
        )
        console.print("[green]Download complete[/green]")
        return downloaded_path
    except Exception as e:
        console.print(f"[bold red]Error downloading '{filename}':[/bold red] {e}")
        return None
