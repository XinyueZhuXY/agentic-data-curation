"""Two compatibility patches to RoboTwin's policy/pi05 (openpi fork) needed to train with its pinned packages.

  cd $OPENPI_ROOT && python /path/to/policies/openpi/patch_openpi.py

- src/openpi/training/checkpoints.py: orbax-checkpoint 0.11.1 (pinned by the fork) has no
  future.CommitFutureAwaitingContractedSignals; the assets-writing callback is awaited directly instead.
- scripts/train.py: drop the num_workers= keyword (the fork's create_data_loader() passes config.num_workers itself
  and rejects the keyword).
Idempotent; the recipe is not changed.
"""

PATCHES = [
    ("src/openpi/training/checkpoints.py",
     "        return [future.CommitFutureAwaitingContractedSignals(asyncio.to_thread(self.save, directory, args))]",
     "        await asyncio.to_thread(self.save, directory, args)\n        return []"),
    ("scripts/train.py",
     "        sharding=data_sharding,\n        num_workers=config.num_workers,\n        shuffle=True,",
     "        sharding=data_sharding,\n        shuffle=True,"),
]


def main() -> None:
    for path, old, new in PATCHES:
        s = open(path).read()
        if old in s:
            open(path, "w").write(s.replace(old, new))
            print(f"patched {path}")
        elif new in s:
            print(f"already patched {path}")
        else:
            raise SystemExit(f"{path}: pattern not found")


if __name__ == "__main__":
    main()
