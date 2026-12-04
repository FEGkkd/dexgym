"""Evaluate a fixed V1-E.2 candidate without training on the qualification set."""

import argparse
from pathlib import Path

from ..config import make_physical_env
from ..contact_qualification import contact_gradients, contact_prediction, load_contact_cases
from ..contact_repair import experiment, read_json, record_run
from ..contact_usefulness import audit_contact_usefulness
from ..evaluate import write_json
from ..train import LIBRARY, TEACHER, file_hash, module_hash
from .model import install_physics_informed_model
from .readiness import digest, evaluate_readiness, freeze_protocol, measure_short_horizons
from .train import _configure


def load_candidate(args):
    runtime = argparse.Namespace(**(vars(args) | {
        "execution_backend": "eager",
        "output": args.output.with_name(args.output.name + "_runtime"),
    }))
    engine, asset, reference, starts, scene, history, manifest, manifest_sha, spec, segments = _configure(runtime)
    artifact = read_json(args.candidate.with_suffix(".json"))
    identity = artifact["identity"]
    if (artifact["checkpoint_sha256"] != file_hash(args.candidate)
            or any(identity.get(name) != scene[name] for name in ("reference_sha256", "scene_sha256", "teacher_sha256"))
            or identity.get("temporal_wrench_segments") != segments):
        raise ValueError("Candidate weights do not match the published physical or temporal contract")
    install_physics_informed_model(engine, identity["architecture"], spec=spec, segments=segments)
    engine.load(args.candidate)
    if module_hash(engine.wm) != artifact["wm_sha256"] or module_hash(engine.actor) != artifact["actor_sha256"]:
        raise ValueError("Loaded WM or Actor differs from the candidate receipt")
    return engine, asset, reference, starts, scene, history, manifest, manifest_sha, spec, segments


def certify(engine, asset, reference, starts, scene, manifest, oracle, path, output, protocol,
            *, seed, max_cases, formal, role="qualification", formal_policy=None):
    output.mkdir(parents=True, exist_ok=False)
    branch = load_contact_cases(path, engine.device, split=role, manifest=manifest, require_substeps=True)
    pred, grad = measure_short_horizons(engine, branch, evidence_role=role)
    binding = dict(model_sha256=module_hash(engine.wm), actor_sha256=module_hash(engine.actor),
                   reference_sha256=reference.sha256, scene_sha256=scene["scene_sha256"],
                   oracle_sha256=digest(oracle))
    write_json(output / "short_prediction.json", pred)
    write_json(output / "short_gradient.json", grad)
    p4 = contact_prediction(engine, branch, evidence=output / "physical_prediction_tensors.pt")
    g4 = contact_gradients(engine, branch, evidence=output / "physical_gradient_tensors.pt")
    p4.update(split=role, model_sha256=binding["model_sha256"], actor_sha256=binding["actor_sha256"])
    g4.update(split=role, model_sha256=binding["model_sha256"], actor_sha256=binding["actor_sha256"])
    write_json(output / "formal_prediction.json", p4)
    write_json(output / "formal_gradient.json", g4)
    probe = make_physical_env(asset.load_model(), reference, starts, num_envs=40, device=str(engine.device),
                             seed=seed + 9907)
    evidence = {}
    for horizon in (1, 2, 4) if formal else (1, 2):
        report = audit_contact_usefulness(engine, probe, path, manifest, output=output / f"usefulness_h{horizon}",
                                          max_cases=max_cases, seed=seed + 7701, horizon=horizon, split=role,
                                          critic_diagnostic=False, current_policy_only=True)
        evidence[str(horizon)] = report
    formal_reward = evidence.get("4")
    if formal_reward is not None:
        formal_reward = dict(formal_reward, model_sha256=formal_reward["evaluated_wm_sha256"],
                             actor_sha256=formal_reward["evaluated_actor_sha256"],
                             reward_usefulness_pass=formal_reward["r0_gate"]["passed"],
                             actor_command_gradient_pass=formal_reward["gradient_path"]["viable_actor_cases"] >= 24)
    result = evaluate_readiness(protocol, oracle, pred, grad, evidence, binding=binding,
                                formal_prediction=p4, formal_gradient=g4, formal_usefulness=formal_reward,
                                formal_policy=formal_policy)
    write_json(output / "readiness.json", result)
    return result


def arguments(parser):
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--candidate", type=Path, required=True)
    parser.add_argument("--replay", type=Path, required=True)
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--oracle", type=Path, required=True)
    parser.add_argument("--protocol", type=Path, required=True)
    parser.add_argument("--development-pairs", type=Path, required=True)
    parser.add_argument("--qualification-pairs", type=Path, required=True)
    parser.add_argument("--library", type=Path, default=LIBRARY)
    parser.add_argument("--teacher", type=Path, default=TEACHER)
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--seed", type=int, default=49)
    parser.add_argument("--max-cases", type=int, default=64)
    return parser


def main():
    parser = arguments(argparse.ArgumentParser(description=__doc__))
    parser.add_argument("--formal", action="store_true")
    parser.add_argument("--formal-policy-receipt", type=Path)
    args = parser.parse_args()
    experiment(args.seed)
    if args.output.exists():
        raise FileExistsError(args.output)
    engine, asset, ref, starts, scene, _, manifest, manifest_sha, _, _ = load_candidate(args)
    protocol = freeze_protocol(args.protocol, development_binding=dict(
        split="development", reference_sha256=ref.sha256,
        development_data_sha256=file_hash(args.development_pairs / "collection_report.json"),
        split_manifest_sha256=manifest_sha))
    result = certify(engine, asset, ref, starts, scene, manifest, read_json(args.oracle), args.qualification_pairs,
                     args.output, protocol, seed=args.seed, max_cases=args.max_cases, formal=args.formal,
                     formal_policy=read_json(args.formal_policy_receipt) if args.formal_policy_receipt else None)
    record_run(args.output, args, scene, evaluated_candidate_sha256=file_hash(args.candidate),
               frozen_readiness_protocol_sha256=file_hash(args.protocol), readiness=result)


if __name__ == "__main__":
    main()
