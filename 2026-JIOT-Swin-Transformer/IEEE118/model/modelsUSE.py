
# model/models.py

import torch
import torch.nn as nn
import torch.nn.functional as F
import numpy as np
from typing import Optional
from torch_geometric.nn import EdgeConv

# bian
class ECN(nn.Module):
    def __init__(self, in_channels, out_channels):
        super(ECN, self).__init__()  # 修改为 ECN
        self.conv1 = EdgeConv(nn=nn.Sequential(
            nn.Linear(2 * in_channels, 64),
            nn.ReLU(),
            nn.Linear(64, 64)
        ))
        self.conv2 = EdgeConv(nn=nn.Sequential(
            nn.Linear(2 * 64, out_channels),
            nn.ReLU(),
            nn.Linear(out_channels, out_channels)
        ))

    def forward(self, x, edge_index):
        x = self.conv1(x, edge_index)  # 在EdgeConv中使用edge_index
        x = F.relu(x)
        x = self.conv2(x, edge_index)
        return x

# 定义patchEmbed
class patchEmbed(nn.Module):
    def __init__(self, patch_size=4, in_channels=3, embed_dim=96, norm_layer=None):
        super(patchEmbed, self).__init__()
        self.patch_size = (patch_size, patch_size)
        self.in_channels = in_channels
        self.embed_dim = embed_dim
        self.proj = nn.Conv2d(in_channels, embed_dim, kernel_size=self.patch_size, stride=self.patch_size)
        self.norm = norm_layer(embed_dim) if norm_layer else nn.Identity()

    def forward(self, x):
        # 支持 3D 输入 (B, L, C)
        if x.ndim == 3:
            B, L, C = x.shape
            H = int(L ** 0.5)  # 假设 L 是 H × W 的展开
            W = H
            x = x.permute(0, 2, 1).view(B, C, H, W)  # 转换为 (B, C, H, W)
        elif x.ndim != 4:
            raise ValueError(f"Expected input to be 3D or 4D, but got {x.ndim}D")

        _, _, H, W = x.shape

        # 如果 H 或 W 不是 patch size 的整数倍，则进行填充
        pad_input = (H % self.patch_size[0] != 0) or (W % self.patch_size[1] != 0)
        if pad_input:
            x = F.pad(
                x, (0, self.patch_size[1] - W % self.patch_size[1], 0, self.patch_size[0] - H % self.patch_size[0])
            )
        x = self.proj(x)  # 应用卷积
        _, _, H, W = x.shape
        x = x.flatten(2).transpose(1, 2)  # 转换为 (B, N, C)
        x = self.norm(x)
        return x, H, W


# 定义patchmerging
class patchmerging(nn.Module):
    def __init__(self, dim, norm_layer=nn.LayerNorm):
        super(patchmerging, self).__init__()

        self.dim = dim
        self.reduction = nn.Linear(4 * dim, 2 * dim, bias=False)
        self.norm = norm_layer(4 * dim)

    def forward(self, x, H, W):
        B, L, C = x.shape
        x = x.view(B, H, W, C)

        # 确保 H 和 W 都是偶数，如果不是则进行填充
        pad_input = (H % 2 != 0) or (W % 2 != 0)
        if pad_input:
            x = F.pad(x, (0, 0, 0, W % 2, 0, H % 2))

        x0 = x[:, 0::2, 0::2, :]  # 左上角
        x1 = x[:, 1::2, 0::2, :]  # 左下角
        x2 = x[:, 0::2, 1::2, :]  # 右上角
        x3 = x[:, 1::2, 1::2, :]  # 右下角

        # 拼接
        x = torch.cat([x0, x1, x2, x3], -1)
        x = x.view(B, -1, 4 * C)

        x = self.norm(x)
        x = self.reduction(x)

        return x

class KANActivation(nn.Module):
    def __init__(self, input_dim, num_functions=2):
        super(KANActivation, self).__init__()
        self.num_functions = num_functions
        self.weights = nn.Parameter(torch.randn(input_dim, num_functions))
        self.biases = nn.Parameter(torch.randn(input_dim, num_functions))

    def forward(self, x):
        expanded_x = x.unsqueeze(-1).expand(-1, -1, -1, self.num_functions)
        activations = torch.sin(expanded_x * self.weights + self.biases)
        result = torch.sum(activations, dim=-1)
        return result

#KANMLP
class MLP(nn.Module):
    def __init__(self, in_features, hidden_features=None, act=KANActivation, drop=0.2):
        super(MLP, self).__init__()
        self.fc1 = nn.Linear(in_features, hidden_features)
        self.act = act(hidden_features)  # 将 hidden_features 作为 input_dim 传入 KANActivation
        self.fc2 = nn.Linear(hidden_features, in_features)
        self.drop = nn.Dropout(drop)

    def forward(self, x):
        x = self.fc1(x)
        x = self.act(x)
        x = self.drop(x)
        x = self.fc2(x)
        x = self.drop(x)
        return x



# 定义WindowAttention
class WindowAttention(nn.Module):
    def __init__(self, dim, window_size, num_heads, qkv_bias=True, attn_drop=0., proj_drop=0.):
        super(WindowAttention, self).__init__()

        self.dim = dim
        self.window_size = window_size
        self.num_heads = num_heads
        head_dim = dim // num_heads
        self.scale = head_dim ** -0.5

        self.relative_position_bias_table = nn.Parameter(
            torch.zeros((2 * window_size[0] - 1) * (2 * window_size[1] - 1), num_heads)
        )

        coords_h = torch.arange(self.window_size[0])
        coords_w = torch.arange(self.window_size[1])
        coords = torch.stack(torch.meshgrid([coords_h, coords_w]))
        coords_flatten = torch.flatten(coords, 1)
        relative_coords = coords_flatten[:, :, None] - coords_flatten[:, None, :]
        relative_coords = relative_coords.permute(1, 2, 0).contiguous()
        relative_coords[:, :, 0] += self.window_size[0] - 1
        relative_coords[:, :, 1] += self.window_size[1] - 1
        relative_coords[:, :, 0] *= 2 * self.window_size[1] - 1
        relative_position_index = relative_coords.sum(-1)
        self.register_buffer('relative_position_index', relative_position_index)

        self.qkv = nn.Linear(dim, dim * 3, bias=qkv_bias)
        self.attn_drop = nn.Dropout(attn_drop)
        self.proj = nn.Linear(dim, dim)
        self.proj_drop = nn.Dropout(proj_drop)

        nn.init.trunc_normal_(self.relative_position_bias_table, std=.02)
        self.softmax = nn.Softmax(dim=-1)

    def forward(self, x, mask: Optional[torch.Tensor] = None):
        B_, N, C = x.shape
        qkv = self.qkv(x).reshape(B_, N, 3, self.num_heads, C // self.num_heads).permute(2, 0, 3, 1, 4)
        q, k, v = qkv.unbind(0)

        q = q * self.scale
        attn = (q @ k.transpose(-2, -1))

        relative_position_bias = self.relative_position_bias_table[self.relative_position_index.view(-1)].view(
            self.window_size[0] * self.window_size[1], self.window_size[0] * self.window_size[1], -1)
        relative_position_bias = relative_position_bias.permute(2, 0, 1).contiguous()
        attn = attn + relative_position_bias.unsqueeze(0)

        if mask is not None:
            num_window = mask.shape[0]
            attn = attn.view(B_ // num_window, num_window, self.num_heads, N, N) + mask.unsqueeze(1).unsqueeze(0)
            attn = attn.view(-1, self.num_heads, N, N)
            attn = self.softmax(attn)
        else:
            attn = self.softmax(attn)

        attn = self.attn_drop(attn)
        x = (attn @ v).transpose(1, 2).reshape(B_, N, C)
        x = self.proj(x)
        x = self.proj_drop(x)

        return x

# 定义SwimTransformerBlock
class SwimTransformerBlock(nn.Module):
    # def __init__(self, dim, num_heads, window_size=7, shift_size=0., mlp_ratio=4., qkv_bias=True, drop=0., attn_drop=0.,
    #              drop_path=0., act_layer=nn.GELU, norm_layer=nn.LayerNorm):
    def __init__(self, dim, num_heads, window_size=7, shift_size=0., mlp_ratio=4., qkv_bias=True, drop=0., attn_drop=0.,
                 drop_path=0., act_layer=KANActivation, norm_layer=nn.LayerNorm):  # 默认使用 KANActivation
        super(SwimTransformerBlock, self).__init__()
        self.dim = dim
        self.num_heads = num_heads
        self.window_size = window_size
        self.shift_size = shift_size
        self.mlp_ratio = mlp_ratio

        self.norm1 = norm_layer(dim)
        self.attn = WindowAttention(
            dim=dim, window_size=(self.window_size, self.window_size), num_heads=num_heads,
            qkv_bias=qkv_bias, attn_drop=attn_drop, proj_drop=drop
        )
        self.drop_path = nn.Identity() if drop_path == 0 else nn.Dropout(drop_path)
        self.norm2 = norm_layer(dim)
        mlp_hidden_dim = int(dim * mlp_ratio)
        self.mlp = MLP(in_features=dim, hidden_features=mlp_hidden_dim, act=act_layer, drop=drop)

    def forward(self, x, attn_mask):
        H, W = self.H, self.W
        B, L, C = x.shape

        shortcut = x
        x = self.norm1(x)
        x = x.view(B, H, W, C)

        x_r = (self.window_size - W % self.window_size) % self.window_size
        x_d = (self.window_size - H % self.window_size) % self.window_size
        x = F.pad(x, (0, 0, 0, x_r, 0, x_d))
        _, Hp, Wp, _ = x.shape

        if self.shift_size > 0:
            shifted_x = torch.roll(x, shifts=(-self.shift_size, -self.shift_size), dims=(1, 2))
        else:
            shifted_x = x
            attn_mask = None

        x_windows = window_partition(shifted_x, self.window_size)
        x_windows = x_windows.view(-1, self.window_size * self.window_size, C)

        attn_windows = self.attn(x_windows, mask=attn_mask)

        attn_windows = attn_windows.view(-1, self.window_size, self.window_size, C)
        shifted_x = window_reverse(attn_windows, self.window_size, Hp, Wp)
        if self.shift_size > 0:
            x = torch.roll(shifted_x, shifts=(self.shift_size, self.shift_size), dims=(1, 2))
        else:
            x = shifted_x
        if x_r > 0 or x_d > 0:
            x = x[:, :H, :W, :].contiguous()

        x = x.view(B, H * W, C)

        x = shortcut + self.drop_path(x)
        x = x + self.drop_path(self.mlp(self.norm2(x)))

        return x

def window_partition(x, window_size: int):
    B, H, W, C = x.shape
    x = x.view(B, H // window_size, window_size, W // window_size, window_size, C)
    windows = x.permute(0, 1, 3, 2, 4, 5).contiguous().view(-1, window_size, window_size, C)
    return windows

def window_reverse(windows, window_size: int, H: int, W: int):
    B = int(windows.shape[0] / (H * W / window_size / window_size))
    x = windows.view(B, H // window_size, W // window_size, window_size, window_size, -1)
    x = x.permute(0, 1, 3, 2, 4, 5).contiguous().view(B, H, W, -1)
    return x

# 定义BasicLayer
class BasicLayer(nn.Module):
    def __init__(self, dim, depth, num_heads, window_size, mlp_ratio=4., qkv_bias=True, drop=0., attn_drop=0.,
                 drop_path=0., norm_layer=nn.LayerNorm, downsample=None):
        super(BasicLayer, self).__init__()

        self.dim = dim
        self.depth = depth
        self.window_size = window_size
        self.shift_size = window_size // 2

        self.blocks = nn.ModuleList([
            SwimTransformerBlock(
                dim=dim, num_heads=num_heads, window_size=window_size,
                shift_size=0 if (i % 2 == 0) else self.shift_size,
                mlp_ratio=mlp_ratio, qkv_bias=qkv_bias, drop=drop, attn_drop=attn_drop,
                drop_path=drop_path[i] if isinstance(drop_path, list) else drop_path,
                norm_layer=norm_layer) for i in range(depth)
        ])
        if downsample is not None:
            self.downsample = downsample(dim=dim, norm_layer=norm_layer)
        else:
            self.downsample = None

    def create_mask(self, x, H, W):
        H_padding = int(np.ceil(H / self.window_size)) * self.window_size
        W_padding = int(np.ceil(W / self.window_size)) * self.window_size
        img_mask = torch.zeros((1, H_padding, W_padding, 1), device=x.device)
        h_slices = (slice(0, -self.window_size),
                    slice(-self.window_size, -self.shift_size),
                    slice(-self.shift_size, None))
        w_slices = (slice(0, -self.window_size),
                    slice(-self.window_size, -self.window_size),
                    slice(-self.window_size, None))

        cnt = 0
        for h in h_slices:
            for w in w_slices:
                img_mask[:, h, w, :] = cnt
                cnt += 1

        mask_windows = window_partition(img_mask, self.window_size)
        mask_windows = mask_windows.view(-1, self.window_size * self.window_size)
        attn_mask = mask_windows.unsqueeze(1) - mask_windows.unsqueeze(2)
        attn_mask = attn_mask.masked_fill(attn_mask != 0, float(-100.)).masked_fill(attn_mask == 0, float(0.0))

        return attn_mask

    def forward(self, x, H, W):
        attn_mask = self.create_mask(x, H, W)
        for blk in self.blocks:
            blk.H, blk.W = H, W
            x = blk(x, attn_mask)
        if self.downsample is not None:
            x = self.downsample(x, H, W)
            H, W = (H + 1) // 2, (W + 1) // 2

        return x, H, W

# 定义SwimTransformer
class SwimTransformer(nn.Module):
    def __init__(self, downsapmle_size=4, in_channels=1, num_classes=1, embed_dim=64, depths=(2, 2, 6, 2),
                 num_heads=(2, 4, 8, 8), window_size=7, mlp_ratio=4.,
                 qkv_bias=True, drop_rate=0., attn_drop_rate=0., drop_path_rate=0.1, norm_layer=nn.LayerNorm,
                 patch_norm=True, **kwargs):
        super(SwimTransformer, self).__init__()

        self.num_classes = num_classes
        self.num_layers = len(depths)
        self.embed_dim = embed_dim
        self.patch_norm = patch_norm
        self.num_features = int(embed_dim * 2 ** (self.num_layers - 1))
        self.mlp_ratio = mlp_ratio

        self.patch_embed = patchEmbed(patch_size=downsapmle_size, in_channels=in_channels, embed_dim=embed_dim,
                                      norm_layer=norm_layer if self.patch_norm else None)
        self.pos_drop = nn.Dropout(p=drop_rate)

        dpr = [x.item() for x in torch.linspace(0, drop_path_rate, sum(depths))]

        self.layers = nn.ModuleList()
        for i_layer in range(self.num_layers):
            layers = BasicLayer(dim=int(embed_dim * 2 ** i_layer),
                                depth=depths[i_layer],
                                num_heads=num_heads[i_layer],
                                window_size=window_size, mlp_ratio=mlp_ratio, qkv_bias=qkv_bias, drop=drop_rate,
                                attn_drop=attn_drop_rate,
                                drop_path=dpr[sum(depths[:i_layer]):sum(depths[:i_layer + 1])], norm_layer=norm_layer,
                                downsample=patchmerging if (i_layer < self.num_layers - 1) else None)
            self.layers.append(layers)

        self.norm = norm_layer(self.num_features)
        self.avgpool = nn.AdaptiveAvgPool1d(1)
        self.head = nn.Linear(self.num_features, num_classes) if num_classes > 0 else nn.Identity()

    def forward(self, x):
        x, H, W = self.patch_embed(x)
        x = self.pos_drop(x)

        for layer in self.layers:
            x, H, W = layer(x, H, W)

        x = self.norm(x)
        x = self.avgpool(x.transpose(1, 2))
        x = torch.flatten(x, 1)
        x = self.head(x)

        return x

    def extract_features(self, x):
        """提取编码器特征并返回跳跃连接"""
        skip_features = []
        x, H, W = self.patch_embed(x)
        x = self.pos_drop(x)

        for layer in self.layers:
            x, H, W = layer(x, H, W)
            skip_features.append(x)  # 保存每一层的输出作为跳跃连接

        x = self.norm(x)  # 最后一层归一化
        return x, skip_features

class PatchExpansion(nn.Module):
    """逐步上采样模块，逆向推导编码器的下采样逻辑"""
    def __init__(self, input_dim, output_dim, scale_factor=2):
        super(PatchExpansion, self).__init__()
        self.proj = nn.Linear(input_dim, output_dim)
        self.scale_factor = scale_factor

    def forward(self, x, H, W):
        B, L, C = x.shape

        # 自动推导 H 和 W
        if H is None or W is None:
            H = 2  # 假设高为2（每行2个特征）
            W = L // H  # 宽为节点数除以高
            if H * W != L:
                raise ValueError(f"无法将长度 {L} 转换为分辨率 {H}×{W}。")

        # 上采样
        x = x.view(B, H, W, C).permute(0, 3, 1, 2)  # 转换为 [B, C, H, W]
        x = F.interpolate(x, scale_factor=(1, 2), mode='bilinear', align_corners=False)
        _, C, H, W = x.shape  # 获取新分辨率
        x = x.permute(0, 2, 3, 1).reshape(B, -1, C)  # 转换回 [B, L, C]

        # 投影
        x = self.proj(x)
        return x, H, W




# 修改后的 SwinTransformerDecoder.__init__
class SwinTransformerDecoder(nn.Module):
    def __init__(self, embed_dim, depths, num_heads, window_size, mlp_ratio=4., qkv_bias=True, norm_layer=nn.LayerNorm):
        super(SwinTransformerDecoder, self).__init__()
        self.num_layers = len(depths)
        self.embed_dim = embed_dim

        self.layers = nn.ModuleList()
        self.skip_projs = nn.ModuleList()

        for i in range(self.num_layers):
            input_dim = int(embed_dim * 2 ** (self.num_layers - 1 - i))
            output_dim = int(embed_dim * 2 ** (self.num_layers - 2 - i)) if i < self.num_layers - 1 else 256

            # PatchExpansion 层
            patch_expansion = PatchExpansion(input_dim=input_dim, output_dim=output_dim)

            # Swin Transformer Block
            swin_block = BasicLayer(
                dim=output_dim,
                depth=depths[i],
                num_heads=num_heads[i],
                window_size=window_size,
                mlp_ratio=mlp_ratio,
                qkv_bias=qkv_bias,
                norm_layer=norm_layer
            )
            self.layers.append(nn.ModuleDict({
                'patch_expansion': patch_expansion,
                'swin_block': swin_block
            }))

            # Skip projection
            self.skip_projs.append(nn.Linear(input_dim, output_dim))

        # **修改输出层**：调整为目标维度 [batch_size, 118, 2]
        self.output_head = nn.Linear(256, 2)  # 将特征维度映射到 2（电压角度和电压幅值）

    def forward(self, x, skip_features):
        H, W = 2, x.shape[1] // 2  # 初始分辨率推导（根据118节点假设高为2，宽为59）

        for i, layer in enumerate(self.layers):
            patch_expansion = layer['patch_expansion']
            swin_block = layer['swin_block']

            # 上采样
            x, H, W = patch_expansion(x, H, W)

            # 跳跃连接特征对齐
            if i < len(skip_features):
                skip_feat = skip_features[-(i + 1)]
                skip_proj = self.skip_projs[i]
                skip_feat_proj = skip_proj(skip_feat)

                # 调整跳跃连接特征的分辨率
                H_prev, W_prev = 2, skip_feat.shape[1] // 2  # 假设跳跃特征图高为2
                skip_feat_proj = skip_feat_proj.view(skip_feat_proj.shape[0], H_prev, W_prev, -1).permute(0, 3, 1, 2)
                skip_feat_proj = F.interpolate(skip_feat_proj, size=(H, W), mode='bilinear', align_corners=False)
                skip_feat_proj = skip_feat_proj.permute(0, 2, 3, 1).reshape(skip_feat_proj.shape[0], -1, x.shape[-1])

                x = x + skip_feat_proj

            x, H, W = swin_block(x, H, W)

        # 确保最终特征数为 118 个节点
        if x.shape[1] < 118:
            padding = 118 - x.shape[1]
            x = F.pad(x, (0, 0, 0, padding, 0, 0), mode='constant', value=0)
        elif x.shape[1] > 118:
            x = x[:, :118, :]

        x = self.output_head(x)  # 最终映射到 2 维特征
        return x


#118节点
class ECN_SwinTransformer(nn.Module):  # 修改类名为 ECN_SwinTransformer
    def __init__(self, ecn_model, swin_model, combined_output_dim=256):
        super(ECN_SwinTransformer, self).__init__()
        self.ecn_model = ecn_model  # 改为 ecn_model
        self.swin_model = swin_model

        ecn_output_dim = 118 * 64  # 假设ECN的输出维度为 118个节点 * 64维特征
        swin_output_dim = 128  # 假设Swin Transformer的输出维度为128

        # 特征融合层
        self.fc_combined = nn.Linear(ecn_output_dim + swin_output_dim, combined_output_dim)
        self.classifier = nn.Linear(combined_output_dim, 118)  # 最终输出118个节点的标签

    def forward(self, x, edge_index):
        # ECN处理
        ecn_features = self.ecn_model(x, edge_index)  # (batch_size, nodes, ecn_output_dim)
        batch_size = x.size(0)
        ecn_features = ecn_features.view(batch_size, -1)  # 将ECN的输出展平

        # Swin Transformer处理
        swin_features = self.swin_model(x.view(batch_size, 1, 118, 4))  # 确保输入的维度是 (batch_size, 1, 118, 4)
        swin_features = swin_features.view(batch_size, -1)  # 展平为二维

        # 特征拼接
        combined_features = torch.cat((ecn_features, swin_features), dim=1)

        # 全连接层进行分类
        combined_output = F.relu(self.fc_combined(combined_features))
        output = self.classifier(combined_output)

        return output
