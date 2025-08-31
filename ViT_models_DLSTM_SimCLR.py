import torch
import torch.nn as nn
import timm

class SimCLR(nn.Module):
    """
    SimCLR自监督对比学习模型，用于特征学习。
    """
    def __init__(self, backbone='vit_base_patch16_224', out_dim=128):
        super(SimCLR, self).__init__()
        # 使用ViT作为SimCLR的backbone
        self.backbone = timm.create_model(backbone, pretrained=True)
        self.backbone.head = nn.Identity()  # 去除分类头

        # 投影层，将特征映射到低维空间
        self.fc = nn.Sequential(
            nn.Linear(self.backbone.num_features, 512),
            nn.ReLU(),
            nn.Linear(512, out_dim)
        )
        self.temperature = 0.07  # 温度参数，用于对比损失计算

    def forward(self, x):
        features = self.backbone(x)  # 从ViT提取特征
        features = self.fc(features)  # 投影到低维空间
        return features

    def contrastive_loss(self, features, labels):
        """
        对比损失函数，计算SimCLR的损失。
        """
        labels = labels.contiguous().view(-1, 1)
        similarity_matrix = torch.matmul(features, features.T) / self.temperature
        labels = torch.eq(labels, labels.T).float()
        loss = nn.CrossEntropyLoss()(similarity_matrix, labels)
        return loss


class ViT_ImageNet_pretrained_no_meteo_with_SimCLR(nn.Module):
    """
    将SimCLR与ViT结合用于PM2.5浓度预测任务（不使用气象数据）。
    """
    def __init__(self, backbone='vit_base_patch16_224', pretrained=True, trainable=False,
                 lstm_hidden_size=256, lstm_num_layers=2, attention_heads=4, simclr_out_dim=128):
        super(ViT_ImageNet_pretrained_no_meteo_with_SimCLR, self).__init__()

        # 添加SimCLR模块
        self.simclr = SimCLR(backbone=backbone, out_dim=simclr_out_dim)  # 使用ViT作为SimCLR的backbone

        # 动态加载主干网络（ViT模型）
        self.net = self._load_backbone(backbone, pretrained)

        # 冻结特征提取层（如果 trainable=False）
        for param in self.net.parameters():
            param.requires_grad = trainable

        # 获取主干网络输出特征的维度
        self.hidden_dim = self._get_hidden_dim()

        # 替换分类头为 Identity 层
        if hasattr(self.net, 'fc'):  # ResNet 等
            self.net.fc = nn.Identity()
        elif hasattr(self.net, 'head'):  # ViT 模型
            self.net.head = nn.Identity()

        # 添加自注意力层
        self.self_attention = nn.Linear(self.hidden_dim, self.hidden_dim)

        # 添加双层 LSTM 层
        self.lstm = nn.LSTM(input_size=self.hidden_dim, hidden_size=lstm_hidden_size,
                            num_layers=lstm_num_layers, batch_first=True, bidirectional=False)

        # **新增模块：多头自注意力层**
        self.multihead_attention = nn.MultiheadAttention(embed_dim=lstm_hidden_size, num_heads=attention_heads, batch_first=True)

        # **新增模块：LayerNorm 层**
        self.layer_norm = nn.LayerNorm(lstm_hidden_size)

        # 全连接层
        self.fc1 = nn.Linear(lstm_hidden_size, 512)
        self.dropout = nn.Dropout(p=0.3)  # 增加 dropout 率
        self.relu = nn.ReLU()
        self.fc2 = nn.Linear(512, 256)  # 增加一层全连接
        self.fc3 = nn.Linear(256, 1)

        # **新增模块：残差连接**
        self.residual_fc = nn.Linear(lstm_hidden_size, lstm_hidden_size)

    def _load_backbone(self, backbone, pretrained):
        """
        动态加载主干网络
        """
        if timm.is_model(backbone):  # 使用 timm 库加载 ViT 或其他模型
            return timm.create_model(backbone, pretrained=pretrained)
        else:
            raise ValueError(f"Backbone '{backbone}' 不被支持或未定义。")

    def _get_hidden_dim(self):
        """
        获取主干网络的输出特征维度
        """
        if hasattr(self.net, 'fc'):  # ResNet
            return self.net.fc.in_features
        elif hasattr(self.net, 'head'):  # ViT
            return self.net.head.in_features
        else:
            raise ValueError("无法确定主干网络的输出特征维度。")

    def forward(self, image):
        # 使用SimCLR进行特征提取
        simclr_features = self.simclr(image)

        # 提取特征
        img_features = self.net(image)  # [batch_size, hidden_dim]
        img_features = img_features.unsqueeze(1)  # [batch_size, seq_len=1, hidden_dim]

        # 自注意力层
        attention_output = self.self_attention(img_features)  # [batch_size, seq_len=1, hidden_dim]

        # 通过双层 LSTM 层
        lstm_out, (h_n, c_n) = self.lstm(attention_output)  # lstm_out: [batch_size, seq_len, lstm_hidden_size]
        lstm_output = h_n[-1]  # [batch_size, lstm_hidden_size]

        # **新增模块：残差连接**
        residual = self.residual_fc(lstm_output)
        lstm_output = lstm_output + residual  # [batch_size, lstm_hidden_size]

        # **新增模块：多头自注意力层**
        lstm_output = lstm_output.unsqueeze(1)  # [batch_size, 1, lstm_hidden_size]
        attn_output, _ = self.multihead_attention(lstm_output, lstm_output, lstm_output)  # [batch_size, 1, lstm_hidden_size]
        attn_output = attn_output.squeeze(1)  # [batch_size, lstm_hidden_size]

        # **新增模块：LayerNorm**
        attn_output = self.layer_norm(attn_output)

        # 全连接层
        x = self.fc1(attn_output)
        x = self.relu(x)
        x = self.dropout(x)
        x = self.fc2(x)  # 新增全连接层
        x = self.relu(x)
        x = self.dropout(x)
        x = self.fc3(x)
        return x

class ViT_ImageNet_pretrained_joint_meteo_with_SimCLR(ViT_ImageNet_pretrained_no_meteo_with_SimCLR):
    """
    ViT 模型，支持气象数据输入，并添加SimCLR特征提取层，双层 LSTM 层，以及多头自注意力、LayerNorm 和残差连接
    """
    def __init__(self, transformed_meteo_size, backbone='vit_b_16', pretrained=True, trainable=False,
                 lstm_hidden_size=256, lstm_num_layers=2, attention_heads=4, simclr_out_dim=128):
        super(ViT_ImageNet_pretrained_joint_meteo_with_SimCLR, self).__init__(
            backbone, pretrained, trainable, lstm_hidden_size, lstm_num_layers, attention_heads, simclr_out_dim
        )

        # 调整全连接层以适应气象数据输入
        self.fc1 = nn.Linear(self.lstm.hidden_size + transformed_meteo_size, 512)
        self.fc2 = nn.Linear(512, 256)  # 增加一层全连接
        self.fc3 = nn.Linear(256, 1)    # 修改最后一层输出
        self.residual_fc_joint = nn.Linear(self.lstm.hidden_size + transformed_meteo_size, self.lstm.hidden_size + transformed_meteo_size)

    def forward(self, image, transformed_meteo_features):
        # 使用SimCLR进行特征提取
        simclr_features = self.simclr(image)

        # 提取特征
        img_features = self.net(image)  # [batch_size, hidden_dim]
        img_features = img_features.unsqueeze(1)  # [batch_size, seq_len=1, hidden_dim]

        # 自注意力层
        attention_output = self.self_attention(img_features)  # [batch_size, seq_len=1, hidden_dim]

        # 通过双层 LSTM 层
        lstm_out, (h_n, c_n) = self.lstm(attention_output)  # lstm_out: [batch_size, seq_len, lstm_hidden_size]
        lstm_output = h_n[-1]  # [batch_size, lstm_hidden_size]

        # **新增模块：残差连接**
        residual = self.residual_fc(lstm_output)
        lstm_output = lstm_output + residual  # [batch_size, lstm_hidden_size]

        # **新增模块：多头自注意力层**
        lstm_output = lstm_output.unsqueeze(1)  # [batch_size, 1, lstm_hidden_size]
        attn_output, _ = self.multihead_attention(lstm_output, lstm_output, lstm_output)  # [batch_size, 1, lstm_hidden_size]
        attn_output = attn_output.squeeze(1)  # [batch_size, lstm_hidden_size]

        # **新增模块：LayerNorm**
        attn_output = self.layer_norm(attn_output)

        # 拼接图像特征与气象特征
        x = torch.cat((attn_output, transformed_meteo_features), dim=-1)  # [batch_size, lstm_hidden_size + meteo_dim]

        # **新增模块：残差连接**
        residual_joint = self.residual_fc_joint(x)
        x = x + residual_joint  # [batch_size, lstm_hidden_size + meteo_dim]

        # 全连接层
        x = self.fc1(x.float())
        x = self.relu(x)
        x = self.dropout(x)
        x = self.fc2(x)  # 新增全连接层
        x = self.relu(x)
        x = self.dropout(x)
        x = self.fc3(x)
        return x
