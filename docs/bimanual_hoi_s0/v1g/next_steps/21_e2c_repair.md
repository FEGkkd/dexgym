# E2c verified WM-only repair and 5,000-update replay

The recovery from update 3,500 to 4,000 performed 2,500 WM optimizer
updates. The Actor and Critic module digests, including running
normalization, and optimizer update counters matched between the two
repair boundaries.

The held Actor repeated its 174-control Native result at 4,000. Warp
median survival was 58. After resuming joint training, the second
5,000-update checkpoint reached 143 Native and 155 Warp median
controls. The initial 5,000 trial had achieved 78 and 121. These two
lineages have separate receipts.

[WM-only repair proof](evidence/E2C/03500_04000_repair.json)
[Second 5,000-update replay](evidence/E2C/repaired_05000.json)
