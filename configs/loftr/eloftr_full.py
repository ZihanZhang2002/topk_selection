from src.config.default import _CN as cfg

# ======================
# Training config
# ======================
cfg.TRAINER.CANONICAL_LR = 8e-3
cfg.TRAINER.WARMUP_STEP = 1875  # 3 epochs
cfg.TRAINER.WARMUP_RATIO = 0.1
cfg.TRAINER.MSLR_MILESTONES = [8, 12, 16, 20, 24]
cfg.TRAINER.RANSAC_PIXEL_THR = 0.5
cfg.TRAINER.OPTIMIZER = "adamw"
cfg.TRAINER.ADAMW_DECAY = 0.1
cfg.TRAINER.EPI_ERR_THR = 5e-4  # recommendation: 5e-4 for ScanNet, 1e-4 for MegaDepth (from SuperGlue)
cfg.TRAINER.GRADIENT_CLIPPING = 0.0

# loss config
cfg.LOFTR.LOSS.FINE_TYPE = 'l2'  # ['l2_with_std', 'l2']
cfg.LOFTR.LOSS.COARSE_OVERLAP_WEIGHT = True
cfg.LOFTR.LOSS.FINE_OVERLAP_WEIGHT = True
cfg.LOFTR.LOSS.LOCAL_WEIGHT = 0.25
cfg.LOFTR.MATCH_COARSE.TRAIN_COARSE_PERCENT = 0.3
cfg.LOFTR.MATCH_COARSE.SPARSE_SPVS = True

# ======================
# Model config
# ======================
cfg.LOFTR.RESOLUTION = (8, 1)
cfg.LOFTR.FINE_WINDOW_SIZE = 8  # window_size in fine_level, must be even
cfg.LOFTR.ALIGN_CORNER = False
cfg.LOFTR.MP = True  # just for reproducing paper, FP16 is much faster on modern GPUs
cfg.LOFTR.REPLACE_NAN = True
cfg.LOFTR.EVAL_TIMES = 5
cfg.LOFTR.COARSE.NO_FLASH = True  # Not use Flash-Attention just for reproducing paper timing
cfg.LOFTR.MATCH_COARSE.THR = 0.2  # recommend 0.2 for full model and 25 for optimized model
cfg.LOFTR.MATCH_FINE.LOCAL_REGRESS_TEMPERATURE = 10.0
cfg.LOFTR.MATCH_FINE.LOCAL_REGRESS_SLICEDIM = 8

# full model config
cfg.DATASET.FP16 = False
cfg.LOFTR.MATCH_COARSE.FP16MATMUL = False

# ======================
# NEW: Score head + pruning config
# ======================

# 启用 coarse score head（训练 & 推理都会跑 score head 前向）
cfg.LOFTR.MATCH_COARSE.SCORE_NET = True
# ScoreHead MLP 的隐藏维度
cfg.LOFTR.MATCH_COARSE.SCORE_HIDDEN_DIM = 128
# 输入拼上原始 coarse 置信度（dual-softmax 的 mconf）
cfg.LOFTR.MATCH_COARSE.SCORE_USE_CONF = True

# 稀疏正则（用于 loss 中的 λ * sigmoid(score).mean()）
cfg.LOFTR.MATCH_COARSE.SPARSE_LAMBDA = 1e-4

# 推理阶段剪枝开关：
# 训练阶段我们不想剪枝，所以默认关闭（=0 / -1）。
# 如果你想在 test 时剪枝，可以在测试用的 config 里改这两个值。
cfg.LOFTR.MATCH_COARSE.INFER_THRESHOLD = 0.0   # e.g. 测试时可以改成 0.2 ~ 0.3
cfg.LOFTR.MATCH_COARSE.INFER_TOPK = -1         # e.g. 测试时可以改成 200

# Score head 分类 loss 权重：>0 表示训练时真的会监督 score head
cfg.LOFTR.LOSS.SCORE_WEIGHT = 1.0
