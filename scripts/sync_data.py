#!/usr/bin/env python
"""Sync data between Google Drive and local directories.

This script syncs data folders bidirectionally with Google Drive using rclone.
Configure sync mappings in configs/sync.yaml.

Usage:
    # Pull data FROM Google Drive
    python scripts/sync_data.py pull                    # Pull all configured folders
    python scripts/sync_data.py pull --only raw         # Pull only 'raw' folder

    # Push data TO Google Drive
    python scripts/sync_data.py push                    # Push all configured folders
    python scripts/sync_data.py push --only processed   # Push only 'processed' folder

    # Other options
    python scripts/sync_data.py pull --dry-run          # Preview without syncing
    python scripts/sync_data.py --list                  # List all configured folders
"""

import argparse
import logging
import subprocess
import sys
from pathlib import Path
from typing import Dict, List, Optional

import yaml

logger = logging.getLogger(__name__)

# Default sync configuration
DEFAULT_CONFIG = {
    "rclone_remote": "google",
    "pull_folders": {
        "raw": {
            "remote_path": "marine_cnn/training_data",
            "local_path": "data/raw",
            "description": "Raw training images and masks from GEE",
        },
    },
    "push_folders": {
        "processed": {
            "local_path": "data/processed",
            "remote_path": "marine_cnn/processed",
            "description": "Processed patches and visualizations",
        },
    },
}


def load_sync_config(config_path: Optional[Path] = None) -> Dict:
    """Load sync configuration from YAML file or use defaults."""
    if config_path is None:
        default_path = Path(__file__).parent.parent / "configs" / "sync.yaml"
        if default_path.exists():
            config_path = default_path
        else:
            logger.info("No sync.yaml found, using default configuration")
            return DEFAULT_CONFIG

    with open(config_path) as f:
        config = yaml.safe_load(f)

    # Handle legacy format (sync_folders -> pull_folders)
    if "sync_folders" in config and "pull_folders" not in config:
        config["pull_folders"] = config.pop("sync_folders")

    return config


def check_rclone() -> bool:
    """Check if rclone is available."""
    try:
        subprocess.run(["rclone", "listremotes"], capture_output=True, check=True)
        return True
    except (subprocess.CalledProcessError, FileNotFoundError):
        return False


def check_remote_exists(remote: str) -> bool:
    """Check if the specified rclone remote exists."""
    result = subprocess.run(["rclone", "listremotes"], capture_output=True, text=True)
    remotes = [r.strip().rstrip(":") for r in result.stdout.strip().split("\n")]
    return remote in remotes


def sync_folder(
    source: str,
    destination: str,
    dry_run: bool = False,
    delete: bool = True,
) -> bool:
    """Sync from source to destination.

    Args:
        source: Source path (local or remote)
        destination: Destination path (local or remote)
        dry_run: If True, only show what would be synced
        delete: If True, delete files in destination not in source

    Returns:
        True if sync succeeded, False otherwise.
    """
    cmd = ["rclone", "sync", source, destination, "--progress"]

    if dry_run:
        cmd.append("--dry-run")

    if not delete:
        cmd = ["rclone", "copy", source, destination, "--progress"]
        if dry_run:
            cmd.append("--dry-run")

    logger.info(f"Syncing {source} -> {destination}")

    try:
        subprocess.run(cmd, check=True)
        return True
    except subprocess.CalledProcessError as e:
        logger.error(f"Sync failed: {e}")
        return False


def do_pull(
    config: Dict,
    folders: Optional[List[str]],
    dry_run: bool,
    project_root: Path,
) -> Dict[str, bool]:
    """Pull folders from remote to local."""
    remote = config.get("rclone_remote", "google")
    pull_folders = config.get("pull_folders", {})

    if folders:
        invalid = set(folders) - set(pull_folders.keys())
        if invalid:
            logger.error(f"Unknown folders: {invalid}. Available: {list(pull_folders.keys())}")
            sys.exit(1)
        folders_to_sync = folders
    else:
        folders_to_sync = list(pull_folders.keys())

    results = {}
    for folder_name in folders_to_sync:
        folder_config = pull_folders[folder_name]
        remote_path = f"{remote}:{folder_config['remote_path']}"
        local_path = project_root / folder_config["local_path"]

        # Ensure local directory exists
        local_path.mkdir(parents=True, exist_ok=True)

        logger.info(f"\n{'='*50}")
        logger.info(f"PULL '{folder_name}': {folder_config.get('description', '')}")
        logger.info(f"{'='*50}")

        success = sync_folder(remote_path, str(local_path), dry_run=dry_run)
        results[folder_name] = success

    return results


def do_push(
    config: Dict,
    folders: Optional[List[str]],
    dry_run: bool,
    project_root: Path,
) -> Dict[str, bool]:
    """Push folders from local to remote."""
    remote = config.get("rclone_remote", "google")
    push_folders = config.get("push_folders", {})

    if folders:
        invalid = set(folders) - set(push_folders.keys())
        if invalid:
            logger.error(f"Unknown folders: {invalid}. Available: {list(push_folders.keys())}")
            sys.exit(1)
        folders_to_sync = folders
    else:
        folders_to_sync = list(push_folders.keys())

    results = {}
    for folder_name in folders_to_sync:
        folder_config = push_folders[folder_name]
        local_path = project_root / folder_config["local_path"]
        remote_path = f"{remote}:{folder_config['remote_path']}"

        if not local_path.exists():
            logger.warning(f"Local path {local_path} does not exist, skipping")
            results[folder_name] = False
            continue

        logger.info(f"\n{'='*50}")
        logger.info(f"PUSH '{folder_name}': {folder_config.get('description', '')}")
        logger.info(f"{'='*50}")

        success = sync_folder(str(local_path), remote_path, dry_run=dry_run)
        results[folder_name] = success

    return results


def list_folders(config: Dict):
    """List all configured sync folders."""
    remote = config.get("rclone_remote", "google")

    print(f"\nConfigured sync folders (remote: {remote})")

    pull_folders = config.get("pull_folders", {})
    if pull_folders:
        print(f"\n{'='*50}")
        print("PULL folders (Google Drive -> Local):")
        print(f"{'='*50}")
        for name, cfg in pull_folders.items():
            print(f"\n  {name}:")
            print(f"    Remote: {remote}:{cfg['remote_path']}")
            print(f"    Local:  {cfg['local_path']}")
            print(f"    Desc:   {cfg.get('description', 'N/A')}")

    push_folders = config.get("push_folders", {})
    if push_folders:
        print(f"\n{'='*50}")
        print("PUSH folders (Local -> Google Drive):")
        print(f"{'='*50}")
        for name, cfg in push_folders.items():
            print(f"\n  {name}:")
            print(f"    Local:  {cfg['local_path']}")
            print(f"    Remote: {remote}:{cfg['remote_path']}")
            print(f"    Desc:   {cfg.get('description', 'N/A')}")


def main():
    parser = argparse.ArgumentParser(
        description="Sync data with Google Drive",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog=__doc__,
    )
    parser.add_argument(
        "action",
        nargs="?",
        choices=["pull", "push"],
        help="Action: 'pull' from GDrive, 'push' to GDrive",
    )
    parser.add_argument(
        "--config",
        type=str,
        default=None,
        help="Path to sync configuration file",
    )
    parser.add_argument(
        "--only",
        type=str,
        nargs="+",
        help="Only sync specified folders",
    )
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Show what would be synced without actually syncing",
    )
    parser.add_argument(
        "--list",
        action="store_true",
        help="List configured sync folders and exit",
    )
    parser.add_argument(
        "-v", "--verbose",
        action="store_true",
        help="Enable verbose logging",
    )

    args = parser.parse_args()

    # Set up logging
    log_level = logging.DEBUG if args.verbose else logging.INFO
    logging.basicConfig(
        level=log_level,
        format="%(asctime)s - %(levelname)s - %(message)s",
    )

    # Load configuration
    config_path = Path(args.config) if args.config else None
    config = load_sync_config(config_path)
    remote = config.get("rclone_remote", "google")

    # List mode
    if args.list:
        list_folders(config)
        return

    # Require action if not listing
    if not args.action:
        parser.print_help()
        print("\nError: Please specify 'pull' or 'push' action, or use --list")
        sys.exit(1)

    # Check rclone
    if not check_rclone():
        logger.error("rclone is not installed or not in PATH")
        sys.exit(1)

    if not check_remote_exists(remote):
        logger.error(f"rclone remote '{remote}' not found. Run 'rclone config' to set up.")
        sys.exit(1)

    project_root = Path(__file__).parent.parent

    # Execute action
    if args.action == "pull":
        results = do_pull(config, args.only, args.dry_run, project_root)
    else:  # push
        results = do_push(config, args.only, args.dry_run, project_root)

    # Summary
    print(f"\n{'='*50}")
    print(f"Sync Summary ({args.action.upper()}):")
    print(f"{'='*50}")
    for folder_name, success in results.items():
        status = "OK" if success else "FAILED"
        print(f"  {folder_name}: {status}")

    if not all(results.values()):
        sys.exit(1)


if __name__ == "__main__":
    main()
