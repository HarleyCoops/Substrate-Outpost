"""Controller-only checkpoint management for the private observation disks."""

import time

from prime_sandboxes import APIError, SandboxError

from common import LEGACY_ENGINE_SHA, check, engine_sha, save
from observability import VOLUME_GIB

CHECKPOINT_ERRORS = (APIError, SandboxError, OSError, RuntimeError, ValueError)


def validate(client, req, owner):
    for mount in req.volumes:
        v = client.volumes.get(mount.name)
        check(
            v.namespace == owner and v.visibility.value == "PRIVATE",
            "private volume check",
        )
        if mount.read_only:
            check(v.head_checkpoint_id, "unpublished input volume")
        else:
            check(
                engine_sha() != LEGACY_ENGINE_SHA,
                "observations require a rebuilt --observe daemon pin",
            )
            check(v.size_gb >= VOLUME_GIB, "need 8192 GiB per observation disk")


class Checkpoints:
    """Never sync a stale mount over a live writer. Keep independent receipts by disk."""

    def __init__(self, client, sid, out, names):
        self.client, self.sid, self.out = client, sid, out
        self.next = 0
        self.disks = {
            name: {"pending": None, "durable": None, "error": None} for name in names
        }

    def store(self):
        save(self.out / "volume-checkpoints.json", self.disks)

    def submit(self, name, disk):
        head = self.client.volumes.publish(self.sid, name, wait=False)
        disk.update(pending=head.id, error=None)
        self.store()

    def wait(self, disk, deadline):
        if disk["pending"]:
            self.client.wait_for_checkpoint(
                disk["pending"], timeout_seconds=max(1, deadline - time.time())
            )
            disk.update(durable=disk["pending"], pending=None, error=None)
            self.store()

    def tick(self):
        if time.monotonic() < self.next:
            return
        self.next = time.monotonic() + 600
        for name, d in self.disks.items():
            try:
                if d["pending"]:
                    cp = self.client.get_checkpoint(d["pending"])
                    if cp.state in ("FAILED", "DELETING") or cp.merge == "failed":
                        d["pending"] = None
                        raise RuntimeError("volume checkpoint failed")
                    if cp.state != "DURABLE" or cp.merge == "pending":
                        continue
                    d.update(durable=d["pending"], pending=None)
                self.submit(name, d)
            except CHECKPOINT_ERRORS as exc:
                d["error"] = type(exc).__name__
                print("Volume checkpoint unavailable", name, d["error"], flush=True)
                self.store()

    def finish(self, deadline, quiesced):
        # Submit all three before waiting for their final merges.
        for name, d in self.disks.items():
            d["final"] = False
            try:
                self.wait(d, deadline)
                self.submit(name, d)
                d["final_id"] = d["pending"]
            except CHECKPOINT_ERRORS as exc:
                d["error"] = type(exc).__name__
        for name, d in self.disks.items():
            if d.get("final_id"):
                try:
                    self.wait(d, deadline)
                    d["final"] = quiesced
                except CHECKPOINT_ERRORS as exc:
                    d["error"] = type(exc).__name__
        self.store()
        check(
            all(d["final"] for d in self.disks.values()),
            "observation checkpoint incomplete, inspect volume-checkpoints.json",
        )
