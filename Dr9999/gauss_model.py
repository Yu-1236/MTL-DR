import torch.nn as nn

class TransformerVAE(nn.Module):
    def __init__(self, feature_dim, hidden_dim, num_heads, num_layers, dropout_rate):
        super(TransformerVAE, self).__init__()
        self.feature_dim = feature_dim
        self.hidden_dim = hidden_dim
        encoder_layer = nn.TransformerEncoderLayer(d_model=self.hidden_dim, nhead=num_heads, dropout=dropout_rate)
        self.transformer_encoder = nn.TransformerEncoder(encoder_layer, num_layers=num_layers)
        self.fc_mean = nn.Linear(hidden_dim, feature_dim)
        self.fc_log_var = nn.Linear(hidden_dim, feature_dim)
        self.fc_embedding = nn.Linear(14, hidden_dim)


    def forward(self, x,Flag = True):
        if Flag:
            batch_size, seq_len, features = x.size()
            # 将输入数据调整维度以符合Transformer的期望输入形式（时间，批次，特征）
            x = x.permute(1, 0, 2)  # Transformer期望的输入维度形式

            # Transformer编码
            x = self.fc_embedding(x)  # 这里x将从(batch_size, seq_len, 9)变为(batch_size, seq_len, hidden_dim)

            x = self.transformer_encoder(x)

            # 把数据重构回（时间，批次，特征）的维度
            x = x.permute(1, 0, 2)

            # 对每个时间步长单独计算均值和对数方差
            means = self.fc_mean(x)  # 这会给出形状为(batch_size, seq_len, feature_dim)的tensor
            log_vars = self.fc_log_var(x)  # 与means一样的形状

        else:
            #     生成第t+1个时刻的真实高斯分布
            batch_size, seq_len, features = x.size()
            # 将输入数据调整维度以符合Transformer的期望输入形式（时间，批次，特征）
            x = x.permute(1, 0, 2)  # Transformer期望的输入维度形式

            # Transformer编码
            x = self.fc_embedding(x)  # 这里x将从(batch_size, seq_len, 9)变为(batch_size, seq_len, hidden_dim)

            x = self.transformer_encoder(x)

            # 把数据重构回（时间，批次，特征）的维度
            x = x.permute(1, 0, 2)

            # 对每个时间步长单独计算均值和对数方差
            means = self.fc_mean(x)  # 这会给出形状为(batch_size, seq_len, feature_dim)的tensor
            log_vars = self.fc_log_var(x)  # 与means一样的形状




        # 你可以选择返回整个序列，或选择一个特定的时间步长
        return means, log_vars
