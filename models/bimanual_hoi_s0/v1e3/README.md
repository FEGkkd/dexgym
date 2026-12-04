# V1-E.3 World Model 检查点

`index.json` 记录锁定资格模型和 40,000 次更新的实际 Adam 续训检查点，包含原始字节大小、完整 SHA-256 以及分片校验值。每个原始 PyTorch 检查点均保留 Model、已冻结 Normalizer、Adam、训练步数和 RNG 状态。资格模型在开放独立数据之前由开发集锁定。

从这个目录还原文件。若索引显示两个角色对应同一份字节，下载一次即可。

```bash
cat locked_resume.pt.gz.part* | gzip -dc > locked_resume.pt
sha256sum locked_resume.pt

# 如果索引中另有 40,000 步的续训文件
cat optimizer_40000.pt.gz.part* | gzip -dc > optimizer_40000.pt
sha256sum optimizer_40000.pt
```

与 `index.json` 中的完整文件 SHA-256 核对。训练档案保存其他检查点回执及在 Ubuntu 上的原始位置。资格数据、真实物理证据和重现入口位于 [V1-E.3 实验目录](../../../docs/bimanual_hoi_s0/v1e3/)。
