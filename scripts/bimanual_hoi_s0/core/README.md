# 共用的双手动作跟踪训练设置

转方块和 take6 两条线的设置合到这里，以后加新轨迹、新物体只加一个小文件。每个数值的依据写在 `shared.toml` 里那一行后面。

| 文件 | 放什么 | 换轨迹 | 换物体 |
|---|---|---|---|
| `shared.toml` | 机器人、手套、定位、扰动、奖励、学习器 | 不改 | 不改 |
| `objects/block.toml` | 摩擦、质量、尺寸误差、压住方块的奖励 | 不改 | 新建一个 |
| `tasks/turn.toml`、`tasks/hands.toml` | 参考动作、起始状态、按这条轨迹算出来的表、练多少轮 | 新建一个 | 新建一个 |
| `runs/*.toml` | 某次试验故意改了什么、为什么 | – | – |

同一项设置只能出现在一层；后面的层要改，必须写在 `[changes]` 里并写原因，否则拒绝启动。写错的开关名也会拒绝。

```
python3 core.py show turn                                   # 现在生效的全部设置，以及每项来自哪一层
python3 core.py diff turn 某次训练.args                      # 和一次训练实际用的设置比
bash place.sh                                               # 把已提交的代码放到训练机 /DATA/dexgym/core（只有这一份）
CARD=0 bash core.sh train 名字 turn --dry                    # 在训练机上：只检查，不开练
CARD=0 bash core.sh train 名字 turn > ../logs/名字.log 2>&1   # 开练
```

开练后会自动核对：训练程序把自己真正读到的全部开关写进 `manifest.json`，和要求的逐项比，结果写成 `名字.verified` 或 `名字.SETTINGS_DIFFER`。
以前 `manifest.json` 里没有手指放开、压住奖励、手腕限速代价等开关，设错了看不出来。

`recorded/` 是三次真实训练记下的设置（46000 轮、`new1_n3`、`take6_r17_press`），`runs/` 里写出它们和共用设置的差别，测试保证逐项还原（`tests/bimanual_hoi_s0/test_core_settings.py`）。

训练中途降学习率不用再重启：`DEXGYM_STAGES='[{"at":5500,"actor_lr_scale":0.25}]'`，默认不开，等对照试验的结论。

**现状（2026-12-26）：** 两条线正在跑的训练没有动，还用各自的脚本；这里只试启动过（`--dry`），没有真正开练。共用设置从 0 练到底是否不比两条线差，还没有验证。
