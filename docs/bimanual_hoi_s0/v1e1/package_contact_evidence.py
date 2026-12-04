"""Package the complete numeric core of each acquired contact branch, losslessly.

The output is one tar.xz per physical role. Every physical branch packet
(including the optional same-world audit) contributes an ordinary unpickled
NPZ under core/. The internal index maps these to the exact source packets,
preserves original receipts and hashes, and records large original-only files.
Full solver/workspace snapshots remain in the original run directories.

    python package_contact_evidence.py --manifest active_contact_splits.json \
        --collection train --collection development --collection qualification \
        --output publication_raw

To inspect: tar -tf publication_raw/train.tar.xz. Extract a core member and
load it with numpy.load(path, allow_pickle=False). Array keys are dotted
paths in the original tensor packet. No GPU is used.
"""

import argparse
from hashlib import file_digest, sha256
from io import BytesIO
import json
from pathlib import Path
import re
import tarfile
from tempfile import NamedTemporaryFile


ROLES = ("train", "development", "qualification")
MAX_BYTES = 90 * 1024**2
BRANCH_FILE = re.compile(r"branches-(\d+)\.pt")
ACQUISITION_FILE = re.compile(r"acquisition-(\d+)\.pt")
CORE_GROUPS = ("initial", "candidate", "trace", "scores", "solver_match_fields")
CORE_VALUES = ("solver_match", "source_snapshot_rows", "center_action", "directions", "direction_id")
# Keep restart inputs and clocks without the solver's derived/contact arenas.
RESTART_FIELDS = ("physics.time", "physics.qpos", "physics.qvel", "physics.act", "physics.ctrl",
                  "physics.qacc_warmstart", "controller.previous_wrist", "progress.cursor", "gravity")
RECEIPTS = ("registration.json", "collection_report.json", "directions.json", "campaign_manifest.json",
            "candidate_wrench_summary.json")


def require(condition, message):
    if not condition:
        raise ValueError(message)


def json_file(path):
    return json.loads(path.read_text(encoding="utf-8"))


def canonical_hash(value):
    content = json.dumps(value, sort_keys=True, indent=2, allow_nan=False) + "\n"
    return sha256(content.encode("utf-8")).hexdigest()


def fingerprint(path):
    with path.open("rb") as stream:
        return {"bytes": path.stat().st_size, "sha256": file_digest(stream, "sha256").hexdigest()}


def numeric_leaves(value, key, arrays, np):
    if isinstance(value, dict):
        for name, child in value.items():
            numeric_leaves(child, f"{key}.{name}", arrays, np)
        return
    if hasattr(value, "detach"):
        value = value.detach().cpu().numpy()
    array = np.asarray(value)
    require(array.dtype.kind in "biuf", f"Unexpected nonnumeric published field: {key}")
    require(key not in arrays, f"Duplicate numeric field: {key}")
    arrays[key] = np.ascontiguousarray(array) if array.ndim else array


def extract_core(packet, branch_steps, np):
    arrays = {}
    for name in (*CORE_GROUPS, *CORE_VALUES):
        require(name in packet, f"Missing core packet field {name}")
        numeric_leaves(packet[name], name, arrays, np)
    if "restored_snapshot" in packet:
        restores = {"parallel": packet["restored_snapshot"]}
    else:
        restores = packet["restored_snapshots"]
    for mode, snapshot in restores.items():
        numeric_leaves(snapshot["world_indices"], f"restart.{mode}.world_indices", arrays, np)
        for name in RESTART_FIELDS:
            if name in snapshot["fields"]:
                numeric_leaves(snapshot["fields"][name], f"restart.{mode}.{name}", arrays, np)

    n = len(arrays["candidate.original_episode_id"])
    require(n > 0, "No cases in an emitted physical branch packet")
    expected = {
        "candidate.reference_cursor": (n,), "candidate.source_world": (n,), "source_snapshot_rows": (n,),
        "candidate.reset_frame": (n,), "candidate.contact_fraction": (n, 2, 6), "direction_id": (n,),
        "solver_match": (n, 4), "center_action": (n, 52), "directions": (n, 52),
        "initial.state": (n, 4, 134), "initial.auxiliary": (n, 4, 24), "initial.observation": (n, 4, 757),
        "trace.state": (n, branch_steps, 4, 134), "trace.issued_command": (n, branch_steps, 4, 64),
        "trace.requested_command": (n, branch_steps, 4, 64), "trace.raw_action": (n, branch_steps, 4, 52),
        "trace.bounded_action": (n, branch_steps, 4, 52), "trace.normalized_issued_residual": (n, branch_steps, 4, 52),
        "trace.flags": (n, branch_steps, 4, 5), "trace.contact_fraction": (n, branch_steps, 4, 2, 6),
        "trace.contact_peak_normal_force": (n, branch_steps, 4, 2, 6), "trace.reward": (n, branch_steps, 4, 4),
        "trace.elapsed_seconds": (n, branch_steps, 4),
    }
    for name, shape in expected.items():
        require(name in arrays and arrays[name].shape == shape, f"Core field {name} does not have shape {shape}")
    return n, arrays


def archive_member(archive, name, content):
    info = tarfile.TarInfo(name)
    info.size = len(content)
    info.mtime = 0
    info.mode = 0o644
    archive.addfile(info, BytesIO(content))
    return {"bytes": info.size, "sha256": sha256(content).hexdigest()}


def verify_archive(path, members):
    found = set()
    with tarfile.open(path, "r|xz") as archive:
        for entry in archive:
            require(entry.isfile() and entry.name in members and entry.name not in found,
                    f"Unexpected archive member {entry.name}")
            expected = members[entry.name]
            with archive.extractfile(entry) as stream:
                require(entry.size == expected["bytes"]
                        and file_digest(stream, "sha256").hexdigest() == expected["sha256"],
                        f"Packaged bytes do not match index for {entry.name}")
            found.add(entry.name)
    require(found == set(members), "Archive verification found missing files")


def source_layout(directory):
    files = {path.name: path for path in sorted(directory.iterdir()) if path.is_file()}
    branches = sorted((path for name, path in files.items() if BRANCH_FILE.fullmatch(name)),
                      key=lambda path: int(BRANCH_FILE.fullmatch(path.name).group(1)))
    acquisition = sorted((path for name, path in files.items() if ACQUISITION_FILE.fullmatch(name)),
                         key=lambda path: int(ACQUISITION_FILE.fullmatch(path.name).group(1)))
    return files, branches, acquisition


def cost_from_receipt(receipt, audit=False):
    output = {}
    for name in ("attempted", "completed"):
        key = f"{name}_physical_controls" if audit else f"{name}_controls"
        output[f"{name}_controls"] = receipt[key]
    output["physical_solver_substeps"] = receipt["physical_solver_substeps"]
    require(0 <= output["completed_controls"] <= output["attempted_controls"]
            and 0 <= output["physical_solver_substeps"] <= 10 * output["attempted_controls"],
            "Invalid solver budget in original receipt")
    return output


def part_metadata(directory, manifest_path, manifest):
    registration = json_file(directory / "registration.json")
    report = json_file(directory / "collection_report.json")
    campaign = json_file(directory / "campaign_manifest.json")
    role = registration["split"]
    require(role in ROLES and role == report["split"], "The original role receipts disagree")
    expected = canonical_hash(manifest)
    require(registration["split_manifest_sha256"] == report["manifest_sha256"] == expected
            and campaign["contact_manifest_sha256"] == fingerprint(manifest_path)["sha256"],
            f"{role} does not use the supplied frozen manifest")
    return role, registration, report, campaign


def package_collection(directory, destination, manifest_path, manifest, load, np, preset):
    role, registration, report, campaign = part_metadata(directory, manifest_path, manifest)
    require(not destination.exists(), f"Find a fresh package output path: {destination}")
    source_files, branches, acquisitions = source_layout(directory)
    require(len(branches) == report["probe_packets"]
            and len(acquisitions) == registration["registered_acquisition_rounds"],
            f"{role} source directory is missing emitted physical packets")
    require([int(BRANCH_FILE.fullmatch(p.name).group(1)) for p in branches] == list(range(len(branches))),
            f"{role} has a gap in original branch indices")
    require([int(ACQUISITION_FILE.fullmatch(p.name).group(1)) for p in acquisitions] == list(range(len(acquisitions))),
            f"{role} has a gap in original acquisition indices")
    has_audit = "same-world-audit.pt" in source_files
    require(has_audit == report["same_world_audit"], f"{role} same-world audit disagrees with the collection receipt")
    packets = [(path, False) for path in branches]
    if has_audit:
        packets.append((source_files["same-world-audit.pt"], True))

    files = {name: fingerprint(path) | {"retention": "original_only"} for name, path in source_files.items()}
    members, packet_index = {}, []
    costs = dict(attempted_controls=0, completed_controls=0, physical_solver_substeps=0)
    included_receipts = set(RECEIPTS) & files.keys()
    included_receipts.update(path.with_suffix(".json").name for path in (*acquisitions, *[p for p, _ in packets]))
    for path in acquisitions:
        receipt = json_file(path.with_suffix(".json"))
        for key, value in cost_from_receipt(receipt).items():
            costs[key] += value

    classical_cases = audit_cases = 0
    with NamedTemporaryFile(dir=destination.parent, prefix=f".{role}-", suffix=".tmp", delete=False) as stream:
        temporary = Path(stream.name)
    try:
        with tarfile.open(temporary, "w:xz", preset=preset) as archive:
            manifest_member = f"lineage/{manifest_path.name}"
            members[manifest_member] = archive_member(archive, manifest_member, manifest_path.read_bytes())
            for name in sorted(included_receipts):
                member = f"receipts/{name}"
                members[member] = archive_member(archive, member, source_files[name].read_bytes())
                files[name].update(retention="embedded_receipt", archive_member=member)

            for path, is_audit in packets:
                receipt_name = path.with_suffix(".json").name
                receipt = json_file(source_files[receipt_name])
                source_snapshot = f"{receipt['source_snapshot_id']}-snapshot.pt"
                require(source_snapshot in files, f"{path.name} refers to missing original snapshot {source_snapshot}")
                packet_cost = cost_from_receipt(receipt, is_audit)
                packet = load(path)
                cases, arrays = extract_core(packet, manifest["branch_steps"], np)
                require(cases * manifest["branch_steps"] * 4 <= packet_cost["attempted_controls"],
                        f"{path.name} contains more matched physical rows than were billed")
                if is_audit:
                    audit_cases += cases
                else:
                    classical_cases += cases
                for key, value in packet_cost.items():
                    costs[key] += value

                buffer = BytesIO()
                np.savez(buffer, **arrays)
                member = f"core/{path.stem}.core.npz"
                members[member] = archive_member(archive, member, buffer.getvalue())
                files[path.name].update(retention="embedded_numeric_core", archive_member=member)
                packet_index.append(dict(original=path.name, original_sha256=files[path.name]["sha256"],
                                         source_snapshot_id=receipt["source_snapshot_id"], source_snapshot=source_snapshot,
                                         source_snapshot_sha256=files[source_snapshot]["sha256"],
                                         receipt=receipt_name, receipt_sha256=files[receipt_name]["sha256"],
                                         member=member, member_sha256=members[member]["sha256"], cases=cases,
                                         kind="same_world_audit" if is_audit else "parallel",
                                         counts=packet_cost,
                                         arrays={name: {"dtype": value.dtype.str, "shape": value.shape}
                                                 for name, value in sorted(arrays.items())}))
                del packet, arrays, buffer

            require(classical_cases == report["matched_probe_cases"], "Packed case counts disagree with actual collection")
            require(all(total == report[key] for key, total in costs.items()),
                    "Packaged physical costs disagree with the source collection receipt")
            index = dict(schema=1, split=role, source_directory_name=directory.name,
                         source_manifest=manifest_member, source_manifest_sha256=members[manifest_member]["sha256"],
                         canonical_manifest_sha256=canonical_hash(manifest), diagnostic_only=campaign["diagnostic_only"],
                         collection_report_sha256=files["collection_report.json"]["sha256"],
                         snapshot_receipt_sha256=campaign.get("snapshot_receipt_sha256"),
                         source_wm_sha256=campaign.get("source_wm_sha256"),
                         code_commit=campaign.get("code_commit"), branches=packet_index,
                         original_files=files, totals=costs, matched_probe_cases=classical_cases,
                         same_world_audit_cases=audit_cases,
                         retention_note="Core arrays preserve original dtypes and every emitted case. Complete acquisition, solver/workspace and optional wrench tensors remain with the original run.")
            members["package_index.json"] = archive_member(
                archive, "package_index.json", (json.dumps(index, indent=2, sort_keys=True, allow_nan=False) + "\n").encode())

        size = temporary.stat().st_size
        require(size < MAX_BYTES, f"{role} archive is {size / 1024**2:.2f} MiB, exceeding the 90 MiB ceiling")
        verify_archive(temporary, members)
        temporary.rename(destination)
    finally:
        temporary.unlink(missing_ok=True)
    return dict(split=role, archive=destination.name, cases=classical_cases, same_world_audit_cases=audit_cases,
                packet_count=len(branches), sha256=fingerprint(destination)["sha256"], bytes=size,
                manifest_sha256=members[manifest_member]["sha256"], **costs)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--collection", type=Path, action="append", required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--preset", type=int, choices=range(1, 10), default=6)
    args = parser.parse_args()
    import numpy as np
    import torch

    torch.set_num_threads(1)
    manifest = json_file(args.manifest)
    runs = [(part_metadata(directory, args.manifest, manifest)[0], directory) for directory in args.collection]
    require(len({path.resolve() for _, path in runs}) == len(runs), "A raw collection was supplied twice")
    args.output.mkdir(parents=True, exist_ok=True)

    def load(path):
        return torch.load(path, map_location="cpu", weights_only=True)

    results = []
    for role, directory in runs:
        filename = role if sum(other == role for other, _ in runs) == 1 else f"{role}-{directory.name}"
        results.append(package_collection(directory, args.output / f"{filename}.tar.xz",
                                          args.manifest, manifest, load, np, args.preset))
    print(json.dumps(dict(schema=1, package_format="tar.xz with lossless numeric NPZ branch packets",
                          packages=results), indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
