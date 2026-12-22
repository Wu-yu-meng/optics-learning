"""注册有限搜索预算的激光腔环境。"""

from gymnasium.envs.registration import register

ENV_ID = "OpticsLaser-v3"
register(id=ENV_ID, entry_point="optics_training.env:LaserEnv")
