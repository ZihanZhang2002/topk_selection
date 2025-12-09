import torch
import torch.nn as nn
import torch.nn.functional as F
from einops.einops import rearrange, repeat

from loguru import logger
import numpy as np

from ..score_head import ScoreHead  # <- ScoreHead

INF = 1e9


def mask_border(m, b: int, v):
    """ Mask borders with value
    Args:
        m (torch.Tensor): [N, H0, W0, H1, W1]
        b (int)
        v (m.dtype)
    """
    if b <= 0:
        return

    m[:, :b] = v
    m[:, :, :b] = v
    m[:, :, :, :b] = v
    m[:, :, :, :, :b] = v
    m[:, -b:] = v
    m[:, :, -b:] = v
    m[:, :, :, -b:] = v
    m[:, :, :, :, -b:] = v


def mask_border_with_padding(m, bd, v, p_m0, p_m1):
    if bd <= 0:
        return

    m[:, :bd] = v
    m[:, :, :bd] = v
    m[:, :, :, :bd] = v
    m[:, :, :, :, :bd] = v

    h0s, w0s = p_m0.sum(1).max(-1)[0].int(), p_m0.sum(-1).max(-1)[0].int()
    h1s, w1s = p_m1.sum(1).max(-1)[0].int(), p_m1.sum(-1).max(-1)[0].int()
    for b_idx, (h0, w0, h1, w1) in enumerate(zip(h0s, w0s, h1s, w1s)):
        m[b_idx, h0 - bd:] = v
        m[b_idx, :, w0 - bd:] = v
        m[b_idx, :, :, h1 - bd:] = v
        m[b_idx, :, :, :, w1 - bd:] = v


def compute_max_candidates(p_m0, p_m1):
    """Compute the max candidates of all pairs within a batch
    
    Args:
        p_m0, p_m1 (torch.Tensor): padded masks
    """
    h0s, w0s = p_m0.sum(1).max(-1)[0], p_m0.sum(-1).max(-1)[0]
    h1s, w1s = p_m1.sum(1).max(-1)[0], p_m1.sum(-1).max(-1)[0]
    max_cand = torch.sum(
        torch.min(torch.stack([h0s * w0s, h1s * w1s], -1), -1)[0])
    return max_cand


class CoarseMatching(nn.Module):
    def __init__(self, config, d_model: int):
        """
        Args:
            config: lower_config 后的 match_coarse dict
            d_model: coarse transformer 的通道维度（例如 256），
                     用来提前构造 ScoreHead
        """
        super().__init__()
        self.config = config
        self.d_model = d_model

        # general config
        self.thr = config['thr']
        self.border_rm = config['border_rm']
        self.temperature = config['dsmax_temperature']
        self.skip_softmax = config['skip_softmax']
        self.fp16matmul = config['fp16matmul']
        # -- # for training fine-level LoFTR
        self.train_coarse_percent = config['train_coarse_percent']
        self.train_pad_num_gt_min = config['train_pad_num_gt_min']

        # ==== score head & pruning config ====
        self.use_score_net = config.get('score_net', False)
        self.score_hidden_dim = config.get('score_hidden_dim', 128)
        self.score_use_conf = config.get('score_use_conf', True)
        self.sparse_lambda = config.get('sparse_lambda', 0.0)
        self.infer_threshold = config.get('infer_threshold', 0.0)
        self.infer_topk = config.get('infer_topk', -1)

        # ✅ 提前构造 ScoreHead（如果启用）
        if self.use_score_net:
            self.score_head = ScoreHead(
                d_model=self.d_model,
                hidden_dim=self.score_hidden_dim,
                use_conf=self.score_use_conf,
            )
        else:
            self.score_head = None

    def forward(self, feat_c0, feat_c1, data, mask_c0=None, mask_c1=None):
        """
        Args:
            feat_c0 (torch.Tensor): [N, L, C]
            feat_c1 (torch.Tensor): [N, S, C]
            data (dict)
            mask_c0 (torch.Tensor): [N, L] (optional)
            mask_c1 (torch.Tensor): [N, S] (optional)
        Update:
            data (dict): {
                'conf_matrix': (torch.Tensor): [N, L, S],
                'b_ids' (torch.Tensor): [M'],
                'i_ids' (torch.Tensor): [M'],
                'j_ids' (torch.Tensor): [M'],
                'm_bids' (torch.Tensor): [M],
                'mkpts0_c' (torch.Tensor): [M, 2],
                'mkpts1_c' (torch.Tensor): [M, 2],
                'mconf' (torch.Tensor): [M],
                'coarse_scores' (torch.Tensor): [M']  # <- NEW
            }
            NOTE: M' != M during training.
        """
        N, L, S, C = feat_c0.size(0), feat_c0.size(1), feat_c1.size(1), feat_c0.size(2)

        # normalize
        feat_c0, feat_c1 = map(lambda feat: feat / feat.shape[-1]**.5,
                               [feat_c0, feat_c1])

        # 1. 相似度矩阵 sim_matrix / conf_matrix
        if self.fp16matmul:
            sim_matrix = torch.einsum("nlc,nsc->nls", feat_c0,
                                      feat_c1) / self.temperature
            if mask_c0 is not None:
                sim_matrix = sim_matrix.masked_fill(
                    ~(mask_c0[..., None] * mask_c1[:, None]).bool(),
                    -1e4
                )
        else:
            with torch.autocast(enabled=False, device_type='cuda'):
                sim_matrix = torch.einsum("nlc,nsc->nls", feat_c0,
                                          feat_c1) / self.temperature
                if mask_c0 is not None:
                    sim_matrix = sim_matrix.float().masked_fill(
                        ~(mask_c0[..., None] * mask_c1[:, None]).bool(),
                        -INF
                    )

        if not self.skip_softmax:
            sim_matrix = F.softmax(sim_matrix, 1) * F.softmax(sim_matrix, 2)

        # conf_matrix 保留下来给 loss / score head 用
        data.update({'conf_matrix': sim_matrix})

        # 2. 原版 coarse match
        coarse_matches = self.get_coarse_match(sim_matrix, data)

        # 3. 如果启用了 score head：计算 coarse_scores，并在推理时做剪枝
        coarse_scores = None
        if self.use_score_net:
            coarse_matches, coarse_scores = self._run_score_head_and_prune(
                feat_c0, feat_c1, sim_matrix, coarse_matches, data
            )
            data['coarse_scores'] = coarse_scores

        # 4. 把（可能已经剪枝后的）结果写回 data
        data.update(coarse_matches)

        # 释放局部引用（真正的 feat_c0/1 仍然由 LoFTR.forward 外层持有，不会影响 fine-level）
        del feat_c0, feat_c1

    def _run_score_head_and_prune(self, feat_c0, feat_c1, conf_matrix, coarse_matches, data):
        """
        在已经有 coarse_matches 的情况下：
        - 训练时：只计算 coarse_scores，写入 data，不剪枝；
        - 推理时：先算 coarse_scores，再根据 INFER_THRESHOLD / INFER_TOPK 对 coarse matches 做剪枝。
        """
        b_ids = coarse_matches['b_ids']
        i_ids = coarse_matches['i_ids']
        j_ids = coarse_matches['j_ids']

        if b_ids.numel() == 0:
            # 没有 coarse match，直接返回
            empty_scores = feat_c0.new_zeros((0,))
            return coarse_matches, empty_scores

        # 一定要先在 __init__ 里构造好 ScoreHead
        assert self.score_head is not None, "ScoreHead is None but use_score_net=True. Check CoarseMatching.__init__."

        # 取出每条 coarse match 对应的 descriptor
        # ✅ 不再 detach，让 score loss 反向到 coarse transformer & backbone
        desc0 = feat_c0[b_ids, i_ids]  # [M', C]
        desc1 = feat_c1[b_ids, j_ids]  # [M', C]

        conf_for_score = None
        if self.score_use_conf:
            conf_for_score = conf_matrix[b_ids, i_ids, j_ids]  # [M']

        coarse_scores = self.score_head(desc0, desc1, conf_for_score)  # [M']

        # 训练阶段：只算 score + loss，不做剪枝，保持原 pipeline 完全一致
        if self.training or (self.infer_threshold <= 0.0 and self.infer_topk <= 0):
            return coarse_matches, coarse_scores

        # 推理阶段：根据 score 做剪枝
        coarse_matches = self._prune_with_scores(coarse_matches, coarse_scores)

        return coarse_matches, coarse_scores

    def _prune_with_scores(self, coarse_matches, coarse_scores):
        """
        推理阶段剪枝逻辑：
        - 用 mconf_new = mconf * sigmoid(coarse_scores)
        - 先按 INFER_THRESHOLD 做一次粗筛
        - 再对每个 batch 内做 INFER_TOPK（如果 >0）
        - 保底：对每个 batch，如果全被剪掉，保留 mconf_new 最大的一条
        """
        b_ids = coarse_matches['b_ids']
        i_ids = coarse_matches['i_ids']
        j_ids = coarse_matches['j_ids']
        m_bids = coarse_matches['m_bids']
        mkpts0_c = coarse_matches['mkpts0_c']
        mkpts1_c = coarse_matches['mkpts1_c']
        mconf = coarse_matches['mconf']

        if m_bids.numel() == 0:
            return coarse_matches

        # 推理阶段没有 gt padding，因此 len(m_bids) == len(b_ids) == len(coarse_scores)
        assert coarse_scores.shape[0] == m_bids.shape[0], \
            f"coarse_scores and m_bids must align in inference, got {coarse_scores.shape[0]} vs {m_bids.shape[0]}"

        score_prob = torch.sigmoid(coarse_scores)          # [M]
        mconf_new = mconf * score_prob                     # [M]

        # 初始 keep：全保留
        keep = torch.ones_like(mconf_new, dtype=torch.bool)

        # 1) 阈值剪枝
        if self.infer_threshold > 0.0:
            keep = keep & (mconf_new >= self.infer_threshold)

        # 2) per-image top-k 剪枝
        if self.infer_topk > 0:
            keep_topk = torch.zeros_like(keep)
            num_batches = int(m_bids.max().item()) + 1
            for b in range(num_batches):
                idx_b = torch.where(m_bids == b)[0]
                if idx_b.numel() == 0:
                    continue
                k = min(self.infer_topk, idx_b.numel())
                scores_b = mconf_new[idx_b]
                topk_local = torch.topk(scores_b, k=k, largest=True)[1]
                keep_topk[idx_b[topk_local]] = True
            keep = keep & keep_topk

        # 3) 保底：每个 batch 至少留 1 个 match
        num_batches = int(m_bids.max().item()) + 1
        for b in range(num_batches):
            idx_b = torch.where(m_bids == b)[0]
            if idx_b.numel() == 0:
                continue
            if not keep[idx_b].any():
                best_local = torch.argmax(mconf_new[idx_b])
                keep[idx_b[best_local]] = True

        # 4) 应用 keep：更新所有 coarse-level match 相关字段
        b_ids = b_ids[keep]
        i_ids = i_ids[keep]
        j_ids = j_ids[keep]
        m_bids = m_bids[keep]
        mkpts0_c = mkpts0_c[keep]
        mkpts1_c = mkpts1_c[keep]
        mconf_new = mconf_new[keep]

        coarse_matches['b_ids'] = b_ids
        coarse_matches['i_ids'] = i_ids
        coarse_matches['j_ids'] = j_ids
        coarse_matches['m_bids'] = m_bids
        coarse_matches['mkpts0_c'] = mkpts0_c
        coarse_matches['mkpts1_c'] = mkpts1_c
        coarse_matches['mconf'] = mconf_new

        return coarse_matches

    @torch.no_grad()
    def get_coarse_match(self, conf_matrix, data):
        """
        Args:
            conf_matrix (torch.Tensor): [N, L, S]
            data (dict): with keys ['hw0_i', 'hw1_i', 'hw0_c', 'hw1_c']
        Returns:
            coarse_matches (dict): {
                'b_ids' (torch.Tensor): [M'],
                'i_ids' (torch.Tensor): [M'],
                'j_ids' (torch.Tensor): [M'],
                'm_bids' (torch.Tensor): [M],
                'mkpts0_c' (torch.Tensor): [M, 2],
                'mkpts1_c' (torch.Tensor): [M, 2],
                'mconf' (torch.Tensor): [M]}
        """
        axes_lengths = {
            'h0c': data['hw0_c'][0],
            'w0c': data['hw0_c'][1],
            'h1c': data['hw1_c'][0],
            'w1c': data['hw1_c'][1]
        }
        _device = conf_matrix.device

        # 1. confidence thresholding
        mask = conf_matrix > self.thr
        mask = rearrange(mask, 'b (h0c w0c) (h1c w1c) -> b h0c w0c h1c w1c',
                         **axes_lengths)

        if 'mask0' not in data:
            mask_border(mask, self.border_rm, False)
        else:
            mask_border_with_padding(mask, self.border_rm, False,
                                     data['mask0'], data['mask1'])
        mask = rearrange(mask, 'b h0c w0c h1c w1c -> b (h0c w0c) (h1c w1c)',
                         **axes_lengths)
            
        # 2. mutual nearest
        mask = mask \
            * (conf_matrix == conf_matrix.max(dim=2, keepdim=True)[0]) \
            * (conf_matrix == conf_matrix.max(dim=1, keepdim=True)[0])

        # 3. find all valid coarse matches
        mask_v, all_j_ids = mask.max(dim=2)
        b_ids, i_ids = torch.where(mask_v)
        j_ids = all_j_ids[b_ids, i_ids]
        mconf = conf_matrix[b_ids, i_ids, j_ids]

        # 4. Random sampling of training samples for fine-level LoFTR
        if self.training:
            if 'mask0' not in data:
                num_candidates_max = mask.size(0) * max(
                    mask.size(1), mask.size(2))
            else:
                num_candidates_max = compute_max_candidates(
                    data['mask0'], data['mask1'])
            num_matches_train = int(num_candidates_max *
                                    self.train_coarse_percent)
            num_matches_pred = len(b_ids)
            assert self.train_pad_num_gt_min < num_matches_train, \
                "min-num-gt-pad should be less than num-train-matches"

            # pred_indices is to select from prediction
            if num_matches_pred <= num_matches_train - self.train_pad_num_gt_min:
                pred_indices = torch.arange(num_matches_pred, device=_device)
            else:
                pred_indices = torch.randint(
                    num_matches_pred,
                    (num_matches_train - self.train_pad_num_gt_min, ),
                    device=_device)

            # gt_pad_indices is to select from gt padding. e.g. max(3787-4800, 200)
            gt_pad_indices = torch.randint(
                    len(data['spv_b_ids']),
                    (max(num_matches_train - num_matches_pred,
                        self.train_pad_num_gt_min), ),
                    device=_device)
            mconf_gt = torch.zeros(len(data['spv_b_ids']), device=_device)  # set conf of gt paddings to all zero

            b_ids, i_ids, j_ids, mconf = map(
                lambda x, y: torch.cat([x[pred_indices], y[gt_pad_indices]],
                                       dim=0),
                *zip([b_ids, data['spv_b_ids']], [i_ids, data['spv_i_ids']],
                     [j_ids, data['spv_j_ids']], [mconf, mconf_gt]))

        # 5. These matches select patches that feed into fine-level network
        coarse_matches = {'b_ids': b_ids, 'i_ids': i_ids, 'j_ids': j_ids}

        # 6. Update with matches in original image resolution
        scale = data['hw0_i'][0] / data['hw0_c'][0]

        scale0 = scale * data['scale0'][b_ids] if 'scale0' in data else scale
        scale1 = scale * data['scale1'][b_ids] if 'scale1' in data else scale
        mkpts0_c = torch.stack(
            [i_ids % data['hw0_c'][1], i_ids // data['hw0_c'][1]],
            dim=1) * scale0
        mkpts1_c = torch.stack(
            [j_ids % data['hw1_c'][1], j_ids // data['hw1_c'][1]],
            dim=1) * scale1

        m_bids = b_ids[mconf != 0]
        coarse_matches.update({
            'm_bids': m_bids,  # mconf == 0 => gt matches
            'mkpts0_c': mkpts0_c[mconf != 0],
            'mkpts1_c': mkpts1_c[mconf != 0],
            'mconf': mconf[mconf != 0]
        })

        return coarse_matches
