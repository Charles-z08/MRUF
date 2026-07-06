import torch
import torch.nn as nn
import torch.nn.functional as F
from ...subNets import BertTextEncoder
from ...subNets.transformers_encoder.transformer import TransformerEncoder


class MRUF(nn.Module):
    def __init__(self, args):
        super(MRUF, self).__init__()

        # ===== 模块开关 =====
        # MCA 对比对齐模块
        self.use_mca = getattr(args, "use_mca", True)
        # Router + UAF（门控 + 不确定性）
        self.use_router = getattr(args, "use_router", True)

        # ------------ 文本编码（BERT 或普通特征） ------------
        if args.use_bert:
            self.text_model = BertTextEncoder(
                use_finetune=args.use_finetune,
                transformers=args.transformers,
                pretrained=args.pretrained
            )
        self.use_bert = args.use_bert

        # ------------ 一些基础超参 ------------
        dst_feature_dims, nheads = args.dst_feature_dim_nheads

        if args.dataset_name == 'mosi':
            if args.need_data_aligned:
                self.len_l, self.len_v, self.len_a = 50, 50, 50
            else:
                self.len_l, self.len_v, self.len_a = 50, 500, 375
        elif args.dataset_name == 'mosei':
            if args.need_data_aligned:
                self.len_l, self.len_v, self.len_a = 50, 50, 50
            else:
                self.len_l, self.len_v, self.len_a = 50, 500, 500

        self.orig_d_l, self.orig_d_a, self.orig_d_v = args.feature_dims
        self.d_l = self.d_a = self.d_v = dst_feature_dims
        self.num_heads = nheads
        self.layers = args.nlevels

        self.attn_dropout = args.attn_dropout
        self.attn_dropout_a = args.attn_dropout_a
        self.attn_dropout_v = args.attn_dropout_v
        self.relu_dropout = args.relu_dropout
        self.embed_dropout = args.embed_dropout
        self.res_dropout = args.res_dropout
        self.output_dropout = args.output_dropout
        self.text_dropout = args.text_dropout
        self.attn_mask = args.attn_mask

        combined_dim_low = self.d_a
        combined_dim_high = 2 * self.d_a
        combined_dim = 2 * (self.d_l + self.d_a + self.d_v) + self.d_l * 3
        output_dim = 1

        # ------------ 1) 1D 卷积投影 ------------
        self.proj_l = nn.Conv1d(self.orig_d_l, self.d_l,
                                kernel_size=args.conv1d_kernel_size_l,
                                padding=0, bias=False)
        self.proj_a = nn.Conv1d(self.orig_d_a, self.d_a,
                                kernel_size=args.conv1d_kernel_size_a,
                                padding=0, bias=False)
        self.proj_v = nn.Conv1d(self.orig_d_v, self.d_v,
                                kernel_size=args.conv1d_kernel_size_v,
                                padding=0, bias=False)

        # ------------ 2.1) modality-specific encoder ------------
        self.encoder_s_l = nn.Conv1d(self.d_l, self.d_l, kernel_size=1, padding=0, bias=False)
        self.encoder_s_v = nn.Conv1d(self.d_v, self.d_v, kernel_size=1, padding=0, bias=False)
        self.encoder_s_a = nn.Conv1d(self.d_a, self.d_a, kernel_size=1, padding=0, bias=False)

        # ------------ 2.2) modality-invariant encoder（共享） ------------
        self.encoder_c = nn.Conv1d(self.d_l, self.d_l, kernel_size=1, padding=0, bias=False)

        # ------------ 3) 解码器（重构） ------------
        self.decoder_l = nn.Conv1d(self.d_l * 2, self.d_l, kernel_size=1, padding=0, bias=False)
        self.decoder_v = nn.Conv1d(self.d_v * 2, self.d_v, kernel_size=1, padding=0, bias=False)
        self.decoder_a = nn.Conv1d(self.d_a * 2, self.d_a, kernel_size=1, padding=0, bias=False)

        # specific 分支 flatten 之后做相似度
        self.proj_cosine_l = nn.Linear(
            combined_dim_low * (self.len_l - args.conv1d_kernel_size_l + 1),
            combined_dim_low
        )
        self.proj_cosine_v = nn.Linear(
            combined_dim_low * (self.len_v - args.conv1d_kernel_size_v + 1),
            combined_dim_low
        )
        self.proj_cosine_a = nn.Linear(
            combined_dim_low * (self.len_a - args.conv1d_kernel_size_a + 1),
            combined_dim_low
        )

        # 对齐 c_l / c_v / c_a 用于 margin loss
        self.align_c_l = nn.Linear(
            combined_dim_low * (self.len_l - args.conv1d_kernel_size_l + 1),
            combined_dim_low
        )
        self.align_c_v = nn.Linear(
            combined_dim_low * (self.len_v - args.conv1d_kernel_size_v + 1),
            combined_dim_low
        )
        self.align_c_a = nn.Linear(
            combined_dim_low * (self.len_a - args.conv1d_kernel_size_a + 1),
            combined_dim_low
        )

        # ------------ invariant 序列自注意力 ------------
        self.self_attentions_c_l = self.get_network(self_type='l')
        self.self_attentions_c_v = self.get_network(self_type='v')
        self.self_attentions_c_a = self.get_network(self_type='a')

        self.proj1_c = nn.Linear(self.d_l * 3, self.d_l * 3)
        self.proj2_c = nn.Linear(self.d_l * 3, self.d_l * 3)
        self.out_layer_c = nn.Linear(self.d_l * 3, output_dim)

        # ------------ 4) Cross-modal attentions ------------
        self.trans_l_with_a = self.get_network(self_type='la')
        self.trans_l_with_v = self.get_network(self_type='lv')
        self.trans_a_with_l = self.get_network(self_type='al')
        self.trans_a_with_v = self.get_network(self_type='av')
        self.trans_v_with_l = self.get_network(self_type='vl')
        self.trans_v_with_a = self.get_network(self_type='va')
        self.trans_l_mem = self.get_network(self_type='l_mem', layers=3)
        self.trans_a_mem = self.get_network(self_type='a_mem', layers=3)
        self.trans_v_mem = self.get_network(self_type='v_mem', layers=3)

        # ------------ 4) homogeneous GD（只用 invariant） ------------
        self.proj1_l_low = nn.Linear(
            combined_dim_low * (self.len_l - args.conv1d_kernel_size_l + 1),
            combined_dim_low
        )
        self.proj2_l_low = nn.Linear(
            combined_dim_low,
            combined_dim_low * (self.len_l - args.conv1d_kernel_size_l + 1)
        )
        self.out_layer_l_low = nn.Linear(
            combined_dim_low * (self.len_l - args.conv1d_kernel_size_l + 1),
            output_dim
        )

        self.proj1_v_low = nn.Linear(
            combined_dim_low * (self.len_v - args.conv1d_kernel_size_v + 1),
            combined_dim_low
        )
        self.proj2_v_low = nn.Linear(
            combined_dim_low,
            combined_dim_low * (self.len_v - args.conv1d_kernel_size_v + 1)
        )
        self.out_layer_v_low = nn.Linear(
            combined_dim_low * (self.len_v - args.conv1d_kernel_size_v + 1),
            output_dim
        )

        self.proj1_a_low = nn.Linear(
            combined_dim_low * (self.len_a - args.conv1d_kernel_size_a + 1),
            combined_dim_low
        )
        self.proj2_a_low = nn.Linear(
            combined_dim_low,
            combined_dim_low * (self.len_a - args.conv1d_kernel_size_a + 1)
        )
        self.out_layer_a_low = nn.Linear(
            combined_dim_low * (self.len_a - args.conv1d_kernel_size_a + 1),
            output_dim
        )

        # ------------ 5) heterogeneous GD（跨模态图） ------------
        self.proj1_l_high = nn.Linear(combined_dim_high, combined_dim_high)
        self.proj2_l_high = nn.Linear(combined_dim_high, combined_dim_high)
        self.out_layer_l_high = nn.Linear(combined_dim_high, output_dim)

        self.proj1_v_high = nn.Linear(combined_dim_high, combined_dim_high)
        self.proj2_v_high = nn.Linear(combined_dim_high, combined_dim_high)
        self.out_layer_v_high = nn.Linear(combined_dim_high, output_dim)

        self.proj1_a_high = nn.Linear(combined_dim_high, combined_dim_high)
        self.proj2_a_high = nn.Linear(combined_dim_high, combined_dim_high)
        self.out_layer_a_high = nn.Linear(combined_dim_high, output_dim)

        # ------------ 6) 最终融合 ------------
        self.weight_l = nn.Linear(2 * self.d_l, 2 * self.d_l)
        self.weight_v = nn.Linear(2 * self.d_v, 2 * self.d_v)
        self.weight_a = nn.Linear(2 * self.d_a, 2 * self.d_a)
        self.weight_c = nn.Linear(3 * self.d_l, 3 * self.d_l)

        self.proj1 = nn.Linear(combined_dim, combined_dim)
        self.proj2 = nn.Linear(combined_dim, combined_dim)
        self.out_layer = nn.Linear(combined_dim, output_dim)

        # ================= Router：模态 / 子空间 / 时间 =================
        # Router 输入： [s_pool(d), c_rep(d), last_h(2d)] => 4d
        router_in_dim = self.d_l * 4
        self.router_feat_mlps = nn.ModuleDict({
            'l': nn.Sequential(
                nn.Linear(router_in_dim, self.d_l),
                nn.ReLU(),
                nn.Linear(self.d_l, self.d_l),
                nn.ReLU(),
            ),
            'a': nn.Sequential(
                nn.Linear(router_in_dim, self.d_a),
                nn.ReLU(),
                nn.Linear(self.d_a, self.d_a),
                nn.ReLU(),
            ),
            'v': nn.Sequential(
                nn.Linear(router_in_dim, self.d_v),
                nn.ReLU(),
                nn.Linear(self.d_v, self.d_v),
                nn.ReLU(),
            ),
        })
        # 模态级 gate（每个模态一个标量）
        self.router_mod_out = nn.ModuleDict({
            'l': nn.Linear(self.d_l, 1),
            'a': nn.Linear(self.d_a, 1),
            'v': nn.Linear(self.d_v, 1),
        })
        # 子空间级 gate： [specific, invariant]
        self.router_sub_out = nn.ModuleDict({
            'l': nn.Linear(self.d_l, 2),
            'a': nn.Linear(self.d_a, 2),
            'v': nn.Linear(self.d_v, 2),
        })
        # 时间级 gate（作用在 invariant 序列上）
        self.time_gate_l = nn.Linear(self.d_l, 1)
        self.time_gate_a = nn.Linear(self.d_a, 1)
        self.time_gate_v = nn.Linear(self.d_v, 1)
        # 模态重要性预测头（和 LOO importance 对齐）
        self.importance_head = nn.Sequential(
            nn.Linear(self.d_l * 3, self.d_l),
            nn.ReLU(),
            nn.Linear(self.d_l, 3),
        )

        # ================= MCA：跨模态对比对齐 =================
        # 把 invariant 句向量投到一个共享对比空间
        self.contrast_dim = self.d_l
        self.contrast_l = nn.Linear(self.d_l, self.contrast_dim)
        self.contrast_a = nn.Linear(self.d_a, self.contrast_dim)
        self.contrast_v = nn.Linear(self.d_v, self.contrast_dim)
        # 可学习温度
        self.contrast_temp = nn.Parameter(torch.tensor(0.07))

        # ================= UAF：不确定性感知融合 =================
        # 给每个模态的 cross-modal 表示 last_h_* 预测方差
        self.uncert_l = nn.Linear(2 * self.d_l, 1)
        self.uncert_a = nn.Linear(2 * self.d_a, 1)
        self.uncert_v = nn.Linear(2 * self.d_v, 1)

    def get_network(self, self_type='l', layers=-1):
        if self_type in ['l', 'al', 'vl']:
            embed_dim, attn_dropout = self.d_l, self.attn_dropout
        elif self_type in ['a', 'la', 'va']:
            embed_dim, attn_dropout = self.d_a, self.attn_dropout_a
        elif self_type in ['v', 'lv', 'av']:
            embed_dim, attn_dropout = self.d_v, self.attn_dropout_v
        elif self_type == 'l_mem':
            embed_dim, attn_dropout = 2 * self.d_l, self.attn_dropout
        elif self_type == 'a_mem':
            embed_dim, attn_dropout = 2 * self.d_a, self.attn_dropout
        elif self_type == 'v_mem':
            embed_dim, attn_dropout = 2 * self.d_v, self.attn_dropout
        else:
            raise ValueError("Unknown network type")

        real_layers = self.layers if layers < 0 else layers

        return TransformerEncoder(
            embed_dim=embed_dim,
            num_heads=self.num_heads,
            layers=real_layers,
            attn_dropout=attn_dropout,
            relu_dropout=self.relu_dropout,
            res_dropout=self.res_dropout,
            embed_dropout=self.embed_dropout,
            attn_mask=self.attn_mask
        )

    def forward(self, text, audio, video, is_distill=False, modality_mask=None):
        # modality_mask: [m_l, m_a, m_v]，0 表示该模态被 “drop”，用于 LOO 监督
        if self.use_bert:
            text = self.text_model(text)
        x_l = F.dropout(text.transpose(1, 2), p=self.text_dropout, training=self.training)
        x_a = audio.transpose(1, 2)
        x_v = video.transpose(1, 2)

        proj_x_l = x_l if self.orig_d_l == self.d_l else self.proj_l(x_l)
        proj_x_a = x_a if self.orig_d_a == self.d_a else self.proj_a(x_a)
        proj_x_v = x_v if self.orig_d_v == self.d_v else self.proj_v(x_v)

        # LOO 模态 mask
        if modality_mask is not None:
            m_l, m_a, m_v = modality_mask
            if m_l == 0:
                proj_x_l = torch.zeros_like(proj_x_l)
            if m_a == 0:
                proj_x_a = torch.zeros_like(proj_x_a)
            if m_v == 0:
                proj_x_v = torch.zeros_like(proj_x_v)

        # ------------ specific / invariant encoder ------------
        s_l = self.encoder_s_l(proj_x_l)
        s_v = self.encoder_s_v(proj_x_v)
        s_a = self.encoder_s_a(proj_x_a)

        c_l = self.encoder_c(proj_x_l)
        c_v = self.encoder_c(proj_x_v)
        c_a = self.encoder_c(proj_x_a)
        c_list = [c_l, c_v, c_a]

        B = x_l.size(0)

        # c 展平对齐（用于 margin 相似度）
        c_l_sim = self.align_c_l(c_l.contiguous().view(B, -1))
        c_v_sim = self.align_c_v(c_v.contiguous().view(B, -1))
        c_a_sim = self.align_c_a(c_a.contiguous().view(B, -1))

        # ------------ 重构 ------------
        recon_l = self.decoder_l(torch.cat([s_l, c_list[0]], dim=1))
        recon_v = self.decoder_v(torch.cat([s_v, c_list[1]], dim=1))
        recon_a = self.decoder_a(torch.cat([s_a, c_list[2]], dim=1))

        s_l_r = self.encoder_s_l(recon_l)
        s_v_r = self.encoder_s_v(recon_v)
        s_a_r = self.encoder_s_a(recon_a)

        # (T, B, D)
        s_l = s_l.permute(2, 0, 1)
        s_v = s_v.permute(2, 0, 1)
        s_a = s_a.permute(2, 0, 1)

        c_l = c_l.permute(2, 0, 1)
        c_v = c_v.permute(2, 0, 1)
        c_a = c_a.permute(2, 0, 1)

        # ------------ homogeneous GD（只用 invariant） ------------
        hs_l_low = c_l.transpose(0, 1).contiguous().view(B, -1)
        repr_l_low = self.proj1_l_low(hs_l_low)
        hs_proj_l_low = self.proj2_l_low(
            F.dropout(F.relu(repr_l_low, inplace=True),
                      p=self.output_dropout, training=self.training))
        hs_proj_l_low += hs_l_low
        logits_l_low = self.out_layer_l_low(hs_proj_l_low)

        hs_v_low = c_v.transpose(0, 1).contiguous().view(B, -1)
        repr_v_low = self.proj1_v_low(hs_v_low)
        hs_proj_v_low = self.proj2_v_low(
            F.dropout(F.relu(repr_v_low, inplace=True),
                      p=self.output_dropout, training=self.training))
        hs_proj_v_low += hs_v_low
        logits_v_low = self.out_layer_v_low(hs_proj_v_low)

        hs_a_low = c_a.transpose(0, 1).contiguous().view(B, -1)
        repr_a_low = self.proj1_a_low(hs_a_low)
        hs_proj_a_low = self.proj2_a_low(
            F.dropout(F.relu(repr_a_low, inplace=True),
                      p=self.output_dropout, training=self.training))
        hs_proj_a_low += hs_a_low
        logits_a_low = self.out_layer_a_low(hs_proj_a_low)

        # specific flatten（similarity / margin）
        proj_s_l = self.proj_cosine_l(s_l.transpose(0, 1).contiguous().view(B, -1))
        proj_s_v = self.proj_cosine_v(s_v.transpose(0, 1).contiguous().view(B, -1))
        proj_s_a = self.proj_cosine_a(s_a.transpose(0, 1).contiguous().view(B, -1))

        # ------------ 时间级 gate 作用于 invariant 序列 ------------
        c_l_seq = c_l.permute(1, 0, 2)  # (B,T,D)
        c_v_seq = c_v.permute(1, 0, 2)
        c_a_seq = c_a.permute(1, 0, 2)

        time_scores_l = torch.sigmoid(self.time_gate_l(c_l_seq))  # (B,T,1)
        time_scores_v = torch.sigmoid(self.time_gate_v(c_v_seq))
        time_scores_a = torch.sigmoid(self.time_gate_a(c_a_seq))

        c_l_time = (time_scores_l * c_l_seq).sum(dim=1) / (time_scores_l.sum(dim=1) + 1e-6)
        c_v_time = (time_scores_v * c_v_seq).sum(dim=1) / (time_scores_v.sum(dim=1) + 1e-6)
        c_a_time = (time_scores_a * c_a_seq).sum(dim=1) / (time_scores_a.sum(dim=1) + 1e-6)

        # ------------ 自注意力 over invariant ------------
        c_l_att = self.self_attentions_c_l(c_l)
        if isinstance(c_l_att, tuple):
            c_l_att = c_l_att[0]
        c_l_att = c_l_att[-1]              # (T,B,D)
        c_l_att_mean = c_l_att.mean(dim=0) # (B,D)

        c_v_att = self.self_attentions_c_v(c_v)
        if isinstance(c_v_att, tuple):
            c_v_att = c_v_att[0]
        c_v_att = c_v_att[-1]
        c_v_att_mean = c_v_att.mean(dim=0)

        c_a_att = self.self_attentions_c_a(c_a)
        if isinstance(c_a_att, tuple):
            c_a_att = c_a_att[0]
        c_a_att = c_a_att[-1]
        c_a_att_mean = c_a_att.mean(dim=0)

        # 时间门控 + 自注意力 融合成 invariant rep
        c_l_rep = 0.5 * (c_l_att_mean + c_l_time)
        c_v_rep = 0.5 * (c_v_att_mean + c_v_time)
        c_a_rep = 0.5 * (c_a_att_mean + c_a_time)

        # ============ MCA：跨模态对比对齐，用 invariant 句向量 ============
        if self.use_mca:
            z_l = F.normalize(self.contrast_l(c_l_rep), dim=-1)  # (B,Dc)
            z_v = F.normalize(self.contrast_v(c_v_rep), dim=-1)
            z_a = F.normalize(self.contrast_a(c_a_rep), dim=-1)

            logits_lv = torch.matmul(z_l, z_v.t()) / self.contrast_temp
            logits_la = torch.matmul(z_l, z_a.t()) / self.contrast_temp
            logits_va = torch.matmul(z_v, z_a.t()) / self.contrast_temp
        else:
            z_l = z_v = z_a = None
            logits_lv = logits_la = logits_va = None

        # auxiliary 的 invariant 融合 logit_c
        c_fusion_aux = torch.cat([c_l_rep, c_v_rep, c_a_rep], dim=1)
        c_proj = self.proj2_c(
            F.dropout(F.relu(self.proj1_c(c_fusion_aux), inplace=True),
                      p=self.output_dropout, training=self.training))
        c_proj += c_fusion_aux
        logits_c = self.out_layer_c(c_proj)

        # ------------ Cross-modal attentions ------------
        # (V,A) -> L
        h_l_with_as = self.trans_l_with_a(s_l, s_a, s_a)
        h_l_with_vs = self.trans_l_with_v(s_l, s_v, s_v)
        h_ls = torch.cat([h_l_with_as, h_l_with_vs], dim=2)
        h_ls = self.trans_l_mem(h_ls)
        if isinstance(h_ls, tuple):
            h_ls = h_ls[0]
        last_h_l_raw = h_ls[-1]  # (B,2d_l)

        # (L,V) -> A
        h_a_with_ls = self.trans_a_with_l(s_a, s_l, s_l)
        h_a_with_vs = self.trans_a_with_v(s_a, s_v, s_v)
        h_as = torch.cat([h_a_with_ls, h_a_with_vs], dim=2)
        h_as = self.trans_a_mem(h_as)
        if isinstance(h_as, tuple):
            h_as = h_as[0]
        last_h_a_raw = h_as[-1]

        # (L,A) -> V
        h_v_with_ls = self.trans_v_with_l(s_v, s_l, s_l)
        h_v_with_as = self.trans_v_with_a(s_v, s_a, s_a)
        h_vs = torch.cat([h_v_with_ls, h_v_with_as], dim=2)
        h_vs = self.trans_v_mem(h_vs)
        if isinstance(h_vs, tuple):
            h_vs = h_vs[0]
        last_h_v_raw = h_vs[-1]

        # 先算 heterogeneous graph（与 Router 是否开启无关）
        hs_proj_l_high = self.proj2_l_high(
            F.dropout(F.relu(self.proj1_l_high(last_h_l_raw), inplace=True),
                      p=self.output_dropout, training=self.training))
        hs_proj_l_high += last_h_l_raw
        logits_l_high = self.out_layer_l_high(hs_proj_l_high)

        hs_proj_v_high = self.proj2_v_high(
            F.dropout(F.relu(self.proj1_v_high(last_h_v_raw), inplace=True),
                      p=self.output_dropout, training=self.training))
        hs_proj_v_high += last_h_v_raw
        logits_v_high = self.out_layer_v_high(hs_proj_v_high)

        hs_proj_a_high = self.proj2_a_high(
            F.dropout(F.relu(self.proj1_a_high(last_h_a_raw), inplace=True),
                      p=self.output_dropout, training=self.training))
        hs_proj_a_high += last_h_a_raw
        logits_a_high = self.out_layer_a_high(hs_proj_a_high)

        # specific 序列池化（两种模式都要用到）
        s_l_seq = s_l.permute(1, 0, 2)  # (B,T,D)
        s_v_seq = s_v.permute(1, 0, 2)
        s_a_seq = s_a.permute(1, 0, 2)
        s_l_pool = s_l_seq.mean(dim=1)
        s_v_pool = s_v_seq.mean(dim=1)
        s_a_pool = s_a_seq.mean(dim=1)

        # 初始化 Router / UAF 相关变量
        log_sigma2_l = log_sigma2_v = log_sigma2_a = None
        sigma2_l = sigma2_v = sigma2_a = None
        router_importance = None
        g_mod = g_mod_final = None
        g_sub_l = g_sub_v = g_sub_a = None

        if self.use_router:
            # ============ UAF：每个模态预测自己的不确定性 ============
            log_sigma2_l = self.uncert_l(last_h_l_raw)  # (B,1)
            log_sigma2_v = self.uncert_v(last_h_v_raw)
            log_sigma2_a = self.uncert_a(last_h_a_raw)

            sigma2_l = torch.exp(log_sigma2_l)
            sigma2_v = torch.exp(log_sigma2_v)
            sigma2_a = torch.exp(log_sigma2_a)

            # ================= Router：模态 / 子空间 / 时间 =================
            # Router 输入：[specific, invariant_rep, cross-modal]
            router_in_l = torch.cat([s_l_pool, c_l_rep, last_h_l_raw], dim=1)
            router_in_v = torch.cat([s_v_pool, c_v_rep, last_h_v_raw], dim=1)
            router_in_a = torch.cat([s_a_pool, c_a_rep, last_h_a_raw], dim=1)

            feat_l = self.router_feat_mlps['l'](router_in_l)
            feat_v = self.router_feat_mlps['v'](router_in_v)
            feat_a = self.router_feat_mlps['a'](router_in_a)

            # 模态级 gate（原始 router 输出）
            g_mod_l = torch.sigmoid(self.router_mod_out['l'](feat_l))  # (B,1)
            g_mod_v = torch.sigmoid(self.router_mod_out['v'](feat_v))
            g_mod_a = torch.sigmoid(self.router_mod_out['a'](feat_a))

            # 子空间级 gate（[specific, invariant]）
            g_sub_l = torch.softmax(self.router_sub_out['l'](feat_l), dim=-1)  # (B,2)
            g_sub_v = torch.softmax(self.router_sub_out['v'](feat_v), dim=-1)
            g_sub_a = torch.softmax(self.router_sub_out['a'](feat_a), dim=-1)

            # 子空间融合后的表征（后面做 c_fusion）
            h_l_sub = g_sub_l[:, 0:1] * s_l_pool + g_sub_l[:, 1:2] * c_l_rep
            h_v_sub = g_sub_v[:, 0:1] * s_v_pool + g_sub_v[:, 1:2] * c_v_rep
            h_a_sub = g_sub_a[:, 0:1] * s_a_pool + g_sub_a[:, 1:2] * c_a_rep

            # 模态重要性预测（和 leave-one-out 的 Im 对齐）
            imp_input = torch.cat([feat_l, feat_v, feat_a], dim=1)  # (B,3d)
            imp_logits = self.importance_head(imp_input)
            router_importance = torch.softmax(imp_logits, dim=-1)   # (B,3) => [l,v,a]

            # ============ UAF：用不确定性调节模态 gate ============
            # 不确定性越大，权重越小；再归一化
            inv_var = torch.cat(
                [1.0 / (sigma2_l + 1e-6),
                 1.0 / (sigma2_v + 1e-6),
                 1.0 / (sigma2_a + 1e-6)],
                dim=1
            )  # (B,3)
            inv_var = inv_var / (inv_var.sum(dim=1, keepdim=True) + 1e-6)

            g_mod = torch.cat([g_mod_l, g_mod_v, g_mod_a], dim=1)  # (B,3)
            g_mod_final = g_mod * inv_var                           # (B,3)

            g_l = g_mod_final[:, 0:1]
            g_v = g_mod_final[:, 1:2]
            g_a = g_mod_final[:, 2:3]
        else:
            # ==== 关闭 Router+UAF：使用简单平均门控 ====
            B = last_h_l_raw.size(0)
            device = last_h_l_raw.device
            # 模态 gate 直接设为 1（不做模态权重学习）
            g_l = torch.ones(B, 1, device=device)
            g_v = torch.ones(B, 1, device=device)
            g_a = torch.ones(B, 1, device=device)

            # 子空间：simple average（不做子空间动态选择）
            h_l_sub = 0.5 * (s_l_pool + c_l_rep)
            h_v_sub = 0.5 * (s_v_pool + c_v_rep)
            h_a_sub = 0.5 * (s_a_pool + c_a_rep)

        # ================= 最终融合（带 gate + 不确定性 / 或简单平均） =================
        last_h_l = torch.sigmoid(self.weight_l(last_h_l_raw)) * g_l
        last_h_v = torch.sigmoid(self.weight_v(last_h_v_raw)) * g_v
        last_h_a = torch.sigmoid(self.weight_a(last_h_a_raw)) * g_a

        h_l_sub = h_l_sub * g_l
        h_v_sub = h_v_sub * g_v
        h_a_sub = h_a_sub * g_a

        c_fusion = torch.cat([h_l_sub, h_v_sub, h_a_sub], dim=1)
        c_fusion = torch.sigmoid(self.weight_c(c_fusion))

        last_hs = torch.cat([last_h_l, last_h_v, last_h_a, c_fusion], dim=1)
        last_hs_proj = self.proj2(
            F.dropout(F.relu(self.proj1(last_hs), inplace=True),
                      p=self.output_dropout, training=self.training))
        last_hs_proj += last_hs

        # 回归输出
        output = self.out_layer(last_hs_proj)

        # ------------ 打包所有中间结果（训练用） ------------
        res = {
            'logits_l_homo': logits_l_low,
            'logits_v_homo': logits_v_low,
            'logits_a_homo': logits_a_low,
            'repr_l_homo': repr_l_low,
            'repr_v_homo': repr_v_low,
            'repr_a_homo': repr_a_low,

            'origin_l': proj_x_l,
            'origin_v': proj_x_v,
            'origin_a': proj_x_a,
            's_l': s_l,
            's_v': s_v,
            's_a': s_a,
            'proj_s_l': proj_s_l,
            'proj_s_v': proj_s_v,
            'proj_s_a': proj_s_a,
            'c_l': c_l,
            'c_v': c_v,
            'c_a': c_a,
            's_l_r': s_l_r,
            's_v_r': s_v_r,
            's_a_r': s_a_r,
            'recon_l': recon_l,
            'recon_v': recon_v,
            'recon_a': recon_a,
            'c_l_sim': c_l_sim,
            'c_v_sim': c_v_sim,
            'c_a_sim': c_a_sim,

            'logits_l_hetero': logits_l_high,
            'logits_v_hetero': logits_v_high,
            'logits_a_hetero': logits_a_high,
            'repr_l_hetero': hs_proj_l_high,
            'repr_v_hetero': hs_proj_v_high,
            'repr_a_hetero': hs_proj_a_high,
            'last_h_l': last_h_l_raw,
            'last_h_v': last_h_v_raw,
            'last_h_a': last_h_a_raw,

            'logits_c': logits_c,
            'output_logit': output,

            # 时间门控（不依赖 Router 开关）
            'time_scores_l': time_scores_l,          # (B,T,1)
            'time_scores_v': time_scores_v,
            'time_scores_a': time_scores_a,
        }

        # Router / UAF 的中间量只在 use_router=True 时导出
        if self.use_router:
            res.update({
                'router_importance': router_importance,  # (B,3) over [l,v,a]
                'mod_gates': g_mod,                      # 原始 router gate（不含不确定性）
                'mod_gates_final': g_mod_final,          # 融合不确定性的最终 gate
                'subspace_gates_l': g_sub_l,
                'subspace_gates_v': g_sub_v,
                'subspace_gates_a': g_sub_a,
                'log_sigma2_l': log_sigma2_l,
                'log_sigma2_v': log_sigma2_v,
                'log_sigma2_a': log_sigma2_a,
                'sigma2_l': sigma2_l,
                'sigma2_v': sigma2_v,
                'sigma2_a': sigma2_a,
            })

        # MCA 相关输出：只有 use_mca=True 时导出，训练器那边会自动根据 key 是否存在决定是否算 loss
        if self.use_mca:
            res.update({
                'contrast_z_l': z_l,
                'contrast_z_v': z_v,
                'contrast_z_a': z_a,
                'contrast_logits_lv': logits_lv,
                'contrast_logits_la': logits_la,
                'contrast_logits_va': logits_va,
                'contrast_temp': self.contrast_temp,
            })

        return res
