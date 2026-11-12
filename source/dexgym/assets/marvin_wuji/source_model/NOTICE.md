# Marvin/Wuji simulation source used by DexGym

The arm-and-mount source is derived from the pinned
`FEGkkd/whole-body-teleop` revision
`5d4c345842f197bffeae7d7e08c4c3718230f9e0`. It retains the arm geometry, joint
properties, support, and the two TCP-to-mount transforms. The original
combined Beta2 source had SHA256
`6e0d569ec28c8ac26a84bfc9a48652b7a11a2f113193c2d3ea4191621280b3ce`.
The current build combines the arm source and the official Hand2.2 inputs.

The Marvin vendor notice is reproduced in `LICENSE.Marvin` (Apache 2.0,
copyright 2025 上海孚晞科技有限公司). The WujiHand2 Beta 2 notice is reproduced in
`LICENSE.Wuji` (MIT, copyright 2025 Wuji Technology). The combined MJCF and
meshes retain their upstream provenance. These notices do not replace any
conditions attached to upstream component files.
