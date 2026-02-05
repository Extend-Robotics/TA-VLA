from openpi.training import config as _config
from openpi.policies import policy_config
from openpi.shared import download
from lerobot.common.datasets.lerobot_dataset import LeRobotDataset
import jax.numpy as jnp


config = _config.get_config("pi0_lora_effort_history")
checkpoint_dir = "/home/er/TA-VLA/checkpoints/MSD"

# Create a trained policy.
policy = policy_config.create_trained_policy(config, checkpoint_dir)

dataset = LeRobotDataset("org/repo",local_files_only = True)
# Run inference on a dummy example.
# example = {
#     "observation/exterior_image_1_left": ...,
#     "observation/wrist_image_left": ...,
#     ...
#     "prompt": "pick up the fork"
# }
# action_chunk = policy.infer(example)["actions"]
sample = dataset[0]
print(dataset[1]["action"])
sample["observation.effort"] = sample["observation.effort"].reshape(1,14)
example = {
    "images": {
        "cam_high": sample["observation.images.cam_high"],
        "cam_left_wrist": sample["observation.images.cam_left_wrist"],
        "cam_right_wrist": sample["observation.images.cam_right_wrist"],
    },
    "state": sample["observation.state"],
    "effort": sample["observation.effort"],
}
action_chunk = policy.infer(example)["actions"]
print(action_chunk)
# print("end")