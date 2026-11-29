from pathlib import Path
import json,sys
from build_causal_native_rmb import main
from dexgym.tasks.direct.wholebody_s05.v1.rmb import teleop_native
from dexgym.tasks.direct.wholebody_s05.v1.rmb.schema import file_sha,write_json

base=Path(sys.argv[1])
job=json.loads((base/"job.json").read_bytes())
args=job["reference_arguments"]
old_load=teleop_native.load_profile
profile_receipt=base/"effective-native-profile.json"
def diagnostic_profile(repo):
    profile=old_load(repo)
    if profile.joint_limit_margin_deg != 8.:
        raise ValueError("Expected the signed 8-degree profile")
    hard_lower=list(profile.lower)
    hard_upper=list(profile.upper)
    solution_lower=list(profile.solution_lower)
    solution_upper=list(profile.solution_upper)
    profile.joint_limit_margin_deg=5.
    if hard_lower!=list(profile.lower) or hard_upper!=list(profile.upper):
        raise ValueError("Hard limits changed")
    write_json(profile_receipt, {
        "parent_uniform_joint_limit_margin_deg":8.,"joint_limit_margin_deg":5.,
        "hard_lower_rad":hard_lower,"hard_upper_rad":hard_upper,
        "solution_lower_rad":solution_lower,"solution_upper_rad":solution_upper,
        "workspace_reserve_m":profile.workspace_reserve_m,
        "workspace_transition_m":profile.workspace_transition_m,
        "override_source_sha256":file_sha(Path(__file__)),
    })
    return profile

teleop_native.load_profile=diagnostic_profile
main(args)
if not profile_receipt.is_file():
    raise ValueError("Native kernel did not load the 5-degree profile")

