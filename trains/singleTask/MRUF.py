import os
import logging
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch import optim
from torch.optim.lr_scheduler import ReduceLROnPlateau
from tqdm import tqdm

from ..utils import MetricsTop, dict_to_str
from .HingeLoss import HingeLoss

logger = logging.getLogger('MMSA')


class MSE(nn.Module):
    def __init__(self):
        super(MSE, self).__init__()

    def forward(self, pred, real):
        diffs = torch.add(real, -pred)
        n = torch.numel(diffs.data)
        mse = torch.sum(diffs.pow(2)) / n
        return mse


class MRUF():
    def __init__(self, args):
        self.args = args
        self.criterion = nn.L1Loss()
        self.cosine = nn.CosineEmbeddingLoss()
        self.metrics = MetricsTop(args.train_mode).getMetics(args.dataset_name)
        self.MSE = MSE()
        self.sim_loss = HingeLoss()
        # Router 监督权重
        self.lambda_router = getattr(args, 'lambda_router', 1.0)
        # MCA 对比损失权重
        self.lambda_mca = getattr(args, 'lambda_mca', 0.0)

        # ===== 根据 数据集 + alignment 建立 ckpt 子目录：pt/<dataset>-aligned / -unaligned =====
        alignment = getattr(args, 'alignment', None)
        if alignment is None:
            # 没有 alignment 字段就用 need_data_aligned 推
            use_aligned = getattr(args, 'need_data_aligned', True)
            alignment = 'aligned' if use_aligned else 'unaligned'

        split_tag = 'aligned' if alignment == 'aligned' else 'unaligned'

        try:
            ds_name = args.dataset_name
        except Exception:
            ds_name = args['dataset_name']

        exp_tag = f"{ds_name}-{split_tag}"
        base_ckpt_dir = './pt'
        self.ckpt_dir = os.path.join(base_ckpt_dir, exp_tag)
        os.makedirs(self.ckpt_dir, exist_ok=True)

    def do_train(self, model, dataloader, return_epoch_results=False):

        # 0: MRUF model, 1: Homo GD, 2: Hetero GD
        params = list(model[0].parameters()) + \
                 list(model[1].parameters()) + \
                 list(model[2].parameters())

        weight_decay = getattr(self.args, 'weight_decay', 0.0)
        optimizer = optim.Adam(params,
                               lr=self.args.learning_rate,
                               weight_decay=weight_decay)
        scheduler = ReduceLROnPlateau(
            optimizer,
            mode='min',
            factor=0.5,
            verbose=True,
            patience=self.args.patience
        )

        epochs, best_epoch = 0, 0
        if return_epoch_results:
            epoch_results = {
                'train': [],
                'valid': [],
                'test': []
            }
        min_or_max = 'min' if self.args.KeyEval in ['Loss'] else 'max'
        best_valid = 1e8 if min_or_max == 'min' else 0

        net_mruf = model[0]
        net_distill_homo = model[1]
        net_distill_hetero = model[2]
        model = [net_mruf, net_distill_homo, net_distill_hetero]
        use_router = getattr(net_mruf, 'use_router', None)
        use_mca = getattr(net_mruf, 'use_mca', None)
        logger.info(
            f"[Config] use_router={use_router}, lambda_router={self.lambda_router}; "
            f"use_mca={use_mca}, lambda_mca={self.lambda_mca}"
        )
        logger.info("Start training......")

        while True:
            epochs += 1
            y_pred, y_true = [], []
            for mod in model:
                mod.train()

            train_loss = 0.0
            left_epochs = self.args.update_epochs

            with tqdm(dataloader['train']) as td:
                for batch_data in td:

                    if left_epochs == self.args.update_epochs:
                        optimizer.zero_grad()
                    left_epochs -= 1

                    vision = batch_data['vision'].to(self.args.device)
                    audio = batch_data['audio'].to(self.args.device)
                    text = batch_data['text'].to(self.args.device)
                    labels = batch_data['labels']['M'].to(self.args.device)
                    labels = labels.view(-1, 1)

                    logits_homo, reprs_homo = [], []
                    logits_hetero, reprs_hetero = [], []

                    # ---------------- 主 forward ----------------
                    output = model[0](text, audio, vision, is_distill=True)

                    # logits for homo GD
                    logits_homo.append(output['logits_l_homo'])
                    logits_homo.append(output['logits_v_homo'])
                    logits_homo.append(output['logits_a_homo'])
                    # reprs for homo GD
                    reprs_homo.append(output['repr_l_homo'])
                    reprs_homo.append(output['repr_v_homo'])
                    reprs_homo.append(output['repr_a_homo'])

                    # logits for hetero GD
                    logits_hetero.append(output['logits_l_hetero'])
                    logits_hetero.append(output['logits_v_hetero'])
                    logits_hetero.append(output['logits_a_hetero'])
                    # reprs for hetero GD
                    reprs_hetero.append(output['repr_l_hetero'])
                    reprs_hetero.append(output['repr_v_hetero'])
                    reprs_hetero.append(output['repr_a_hetero'])

                    logits_homo = torch.stack(logits_homo)      # (3, B, 1)
                    reprs_homo = torch.stack(reprs_homo)        # (3, B, H)
                    logits_hetero = torch.stack(logits_hetero)  # (3, B, 1)
                    reprs_hetero = torch.stack(reprs_hetero)    # (3, B, 2H)

                    # ---------------- Router gate：模态级 gate ----------------
                    if 'mod_gates' in output:
                        # (B,3) -> (3,B,1)
                        gate_factors = output['mod_gates'].transpose(0, 1).unsqueeze(-1)
                        logits_homo = logits_homo * gate_factors
                        logits_hetero = logits_hetero * gate_factors
                        reprs_homo = reprs_homo * gate_factors
                        reprs_hetero = reprs_hetero * gate_factors

                    # ---------------- Graph Distillation ----------------
                    ret_homo = model[1](logits_homo, reprs_homo)
                    if isinstance(ret_homo, tuple):
                        edges_homo = ret_homo[0]
                        edges_origin_homo = ret_homo[1] if len(ret_homo) > 1 else None
                    else:
                        edges_homo = ret_homo
                        edges_origin_homo = None

                    ret_hetero = model[2](logits_hetero, reprs_hetero)
                    if isinstance(ret_hetero, tuple):
                        edges_hetero = ret_hetero[0]
                        edges_origin_hetero = ret_hetero[1] if len(ret_hetero) > 1 else None
                    else:
                        edges_hetero = ret_hetero
                        edges_origin_hetero = None

                    # ---------------- 任务损失（回归） ----------------
                    loss_task_all = self.criterion(output['output_logit'], labels)
                    loss_task_l_homo = self.criterion(output['logits_l_homo'], labels)
                    loss_task_v_homo = self.criterion(output['logits_v_homo'], labels)
                    loss_task_a_homo = self.criterion(output['logits_a_homo'], labels)
                    loss_task_l_hetero = self.criterion(output['logits_l_hetero'], labels)
                    loss_task_v_hetero = self.criterion(output['logits_v_hetero'], labels)
                    loss_task_a_hetero = self.criterion(output['logits_a_hetero'], labels)
                    loss_task_c = self.criterion(output['logits_c'], labels)
                    loss_task = (loss_task_all +
                                 loss_task_l_homo + loss_task_v_homo + loss_task_a_homo +
                                 loss_task_l_hetero + loss_task_v_hetero + loss_task_a_hetero +
                                 loss_task_c)

                    # ---------------- 重构 & cycle ----------------
                    loss_recon_l = self.MSE(output['recon_l'], output['origin_l'])
                    loss_recon_v = self.MSE(output['recon_v'], output['origin_v'])
                    loss_recon_a = self.MSE(output['recon_a'], output['origin_a'])
                    loss_recon = loss_recon_l + loss_recon_v + loss_recon_a

                    loss_sl_slr = self.MSE(output['s_l'].permute(1, 2, 0), output['s_l_r'])
                    loss_sv_slv = self.MSE(output['s_v'].permute(1, 2, 0), output['s_v_r'])
                    loss_sa_sla = self.MSE(output['s_a'].permute(1, 2, 0), output['s_a_r'])
                    loss_s_sr = loss_sl_slr + loss_sv_slv + loss_sa_sla

                    # ---------------- orth：s 和 c 正交 ----------------
                    def _cos_ort(s, c):
                        s_flat = s.reshape(-1, s.size(-1))
                        c_flat = c.reshape(-1, c.size(-1))
                        target = torch.full((s_flat.size(0),), -1.0, device=self.args.device)
                        return self.cosine(s_flat, c_flat, target)

                    loss_ort_l = _cos_ort(output['s_l'], output['c_l'])
                    loss_ort_v = _cos_ort(output['s_v'], output['c_v'])
                    loss_ort_a = _cos_ort(output['s_a'], output['c_a'])
                    loss_ort = loss_ort_l + loss_ort_v + loss_ort_a

                    # ---------------- margin 相似度（修正版） ----------------
                    c_l, c_v, c_a = output['c_l_sim'], output['c_v_sim'], output['c_a_sim']  # (B,D)
                    feats = torch.cat([c_l, c_v, c_a], dim=0)  # (3B,D)
                    label_scalar = labels.view(labels.size(0), -1)[:, 0]  # (B,)
                    ids = label_scalar.repeat(3)  # (3B,)
                    loss_sim = self.sim_loss(ids, feats)

                    # ---------------- MCA 对比损失（InfoNCE） ----------------
                    loss_mca = 0.0
                    if all(k in output for k in
                           ['contrast_logits_lv', 'contrast_logits_la', 'contrast_logits_va']):
                        B = labels.size(0)
                        device = labels.device
                        idx = torch.arange(B, device=device)

                        logits_lv = output['contrast_logits_lv']   # (B,B)
                        logits_la = output['contrast_logits_la']
                        logits_va = output['contrast_logits_va']

                        L_lv = F.cross_entropy(logits_lv, idx)
                        L_vl = F.cross_entropy(logits_lv.t(), idx)
                        L_la = F.cross_entropy(logits_la, idx)
                        L_al = F.cross_entropy(logits_la.t(), idx)
                        L_va = F.cross_entropy(logits_va, idx)
                        L_av = F.cross_entropy(logits_va.t(), idx)

                        loss_mca = (L_lv + L_vl + L_la + L_al + L_va + L_av) / 6.0
                        loss_mca = self.lambda_mca * loss_mca

                    # ---------------- Graph Distillation loss ----------------
                    loss_reg_homo, loss_logit_homo, loss_repr_homo = \
                        model[1].distillation_loss(logits_homo, reprs_homo, edges_homo)
                    graph_distill_loss_homo = 0.05 * (loss_logit_homo + loss_reg_homo)

                    loss_reg_hetero, loss_logit_hetero, loss_repr_hetero = \
                        model[2].distillation_loss(logits_hetero, reprs_hetero, edges_hetero)
                    graph_distill_loss_hetero = 0.05 * (loss_logit_hetero + loss_repr_hetero + loss_reg_hetero)

                    # ---------------- Leave-One-Out 路由监督 ----------------
                    if 'router_importance' in output:
                        with torch.no_grad():
                            err_all = torch.abs(output['output_logit'] - labels)  # (B,1)

                            out_drop_l = model[0](text, audio, vision,
                                                  is_distill=True,
                                                  modality_mask=[0, 1, 1])
                            out_drop_v = model[0](text, audio, vision,
                                                  is_distill=True,
                                                  modality_mask=[1, 1, 0])
                            out_drop_a = model[0](text, audio, vision,
                                                  is_distill=True,
                                                  modality_mask=[1, 0, 1])

                            err_drop_l = torch.abs(out_drop_l['output_logit'] - labels)
                            err_drop_v = torch.abs(out_drop_v['output_logit'] - labels)
                            err_drop_a = torch.abs(out_drop_a['output_logit'] - labels)

                            delta_l = F.relu(err_drop_l - err_all)
                            delta_v = F.relu(err_drop_v - err_all)
                            delta_a = F.relu(err_drop_a - err_all)

                            delta = torch.cat([delta_l, delta_v, delta_a], dim=1)  # (B,3)
                            teacher_importance = delta / (delta.sum(dim=1, keepdim=True) + 1e-8)

                        router_importance = output['router_importance']  # (B,3)
                        loss_router = F.mse_loss(router_importance, teacher_importance)
                    else:
                        loss_router = 0.0

                    # ---------------- 正则项合并 ----------------
                    reg_loss = loss_s_sr + loss_recon + (loss_sim + loss_ort) * 0.1

                    combined_loss = (
                        loss_task +
                        graph_distill_loss_homo +
                        graph_distill_loss_hetero +
                        0.1 * reg_loss +
                        self.lambda_router * loss_router +
                        loss_mca
                    )

                    combined_loss.backward()

                    if self.args.grad_clip != -1.0:
                        nn.utils.clip_grad_value_(params, self.args.grad_clip)

                    train_loss += combined_loss.item()

                    y_pred.append(output['output_logit'].cpu())
                    y_true.append(labels.cpu())

                    if not left_epochs:
                        optimizer.step()
                        left_epochs = self.args.update_epochs
                if not left_epochs:
                    optimizer.step()

            train_loss = train_loss / len(dataloader['train'])
            pred, true = torch.cat(y_pred), torch.cat(y_true)
            train_results = self.metrics(pred, true)
            logger.info(
                f">> Epoch: {epochs} "
                f"TRAIN-({self.args.model_name}) [{epochs - best_epoch}/{epochs}/{self.args.cur_seed}] "
                f">> total_loss: {round(train_loss, 4)} "
                f"{dict_to_str(train_results)}"
            )

            # 验证
            val_results = self.do_test(model[0], dataloader['valid'], mode="VAL")
            test_results = self.do_test(model[0], dataloader['test'], mode="TEST")
            cur_valid = val_results[self.args.KeyEval]
            scheduler.step(val_results['Loss'])

            # ===== 保存 ckpt：latest + best（覆盖写），都写到 self.ckpt_dir =====
            latest_path = os.path.join(self.ckpt_dir, 'latest.pth')
            torch.save(model[0].state_dict(), latest_path)

            isBetter = cur_valid <= (best_valid - 1e-6) if min_or_max == 'min' else cur_valid >= (best_valid + 1e-6)
            if isBetter:
                best_valid, best_epoch = cur_valid, epochs
                best_path = os.path.join(self.ckpt_dir, 'best.pth')
                torch.save(model[0].state_dict(), best_path)

            if return_epoch_results:
                train_results["Loss"] = train_loss
                epoch_results['train'].append(train_results)
                epoch_results['valid'].append(val_results)
                epoch_results['test'].append(test_results)

            # early stop
            if epochs - best_epoch >= self.args.early_stop:
                return epoch_results if return_epoch_results else None

    def do_test(self, model, dataloader, mode="VAL", return_sample_results=False):

        # 既兼容直接传 net_mruf，也兼容传 [net_mruf, ...]
        if isinstance(model, (list, tuple)):
            model = model[0]

        model.eval()
        y_pred, y_true = [], []

        eval_loss = 0.0
        if return_sample_results:
            ids, sample_results = [], []
            all_labels = []
            features = {
                "Feature_t": [],
                "Feature_a": [],
                "Feature_v": [],
                "Feature_f": [],
            }

        with torch.no_grad():
            with tqdm(dataloader) as td:
                for batch_data in td:
                    vision = batch_data['vision'].to(self.args.device)
                    audio = batch_data['audio'].to(self.args.device)
                    text = batch_data['text'].to(self.args.device)
                    labels = batch_data['labels']['M'].to(self.args.device)
                    labels = labels.view(-1, 1)
                    output = model(text, audio, vision, is_distill=True)
                    loss = self.criterion(output['output_logit'], labels)
                    eval_loss += loss.item()
                    y_pred.append(output['output_logit'].cpu())
                    y_true.append(labels.cpu())

        eval_loss = eval_loss / len(dataloader)
        pred, true = torch.cat(y_pred), torch.cat(y_true)

        eval_results = self.metrics(pred, true)
        eval_results["Loss"] = round(eval_loss, 4)
        logger.info(f"{mode}-({self.args.model_name}) >> {dict_to_str(eval_results)}")

        if return_sample_results:
            eval_results["Ids"] = ids
            eval_results["SResults"] = sample_results
            for k in features.keys():
                features[k] = np.concatenate(features[k], axis=0)
            eval_results['Features'] = features
            eval_results['Labels'] = all_labels

        return eval_results