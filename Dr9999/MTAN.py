import math

from torch.cuda import random

import numpy as np
import torch
import torch.nn as nn
from Transformer import  TransformerLayer,TransformerEncoder
from TransformerLayer_task import TransformerLayer_task
from ResNet import ResNet18
from noise import pnoise3

class MultiHeadSelfAttention(nn.Module):
    def __init__(self, input_dim, num_heads, head_dim):
        super(MultiHeadSelfAttention, self).__init__()
        assert input_dim % num_heads == 0

        self.input_dim = input_dim
        self.num_heads = num_heads
        self.head_dim = head_dim
        self.total_dim = num_heads * head_dim

        self.query_conv = nn.Conv2d(input_dim, input_dim, kernel_size=1)
        self.key_conv = nn.Conv2d(input_dim, input_dim, kernel_size=1)
        self.value_conv = nn.Conv2d(input_dim, input_dim, kernel_size=1)

        self.dropout = nn.Dropout(0.1)
        self.downconv = nn.Linear(input_dim,head_dim)
        self.avg1 = nn.AvgPool2d(kernel_size=3, stride=2)
        self.avg2 = nn.AvgPool2d(kernel_size=3, stride=2)

    def split_heads(self, x, batch_size):
        x = x.view(batch_size, self.num_heads, self.head_dim//self.num_heads,-1)
        return x.permute(0, 1, 3, 2)
    def asd(self,input,output,x):
        self.ac = nn.Linear(input,output)
        self.ac = self.ac.to(x.device)
        x = self.ac(x)
        return x
    def forward(self, x, mask=None):
        batch_size, seq_len, w, h = x.size()

        query = self.query_conv(x).view(batch_size, seq_len, -1)
        key = self.key_conv(x).view(batch_size, seq_len, -1)
        value = self.value_conv(x).view(batch_size, seq_len, -1)

        query = self.split_heads(query, batch_size)
        key = self.split_heads(key, batch_size)
        value = self.split_heads(value, batch_size)

        scores = torch.matmul(query, key.transpose(-2, -1)) / torch.sqrt(
            torch.tensor(self.head_dim, dtype=torch.float32))

        if mask is not None:
            scores.masked_fill_(mask == 0, float('-inf'))

        attention_weights = torch.nn.functional.softmax(scores,dim=-1)
        attention_weights = self.dropout(attention_weights)

        context = torch.matmul(attention_weights, value)

        output = context.permute(0, 2, 1, 3).contiguous().view(batch_size, seq_len, w,h)
        # output = self.avg1(output)
        # output = self.avg2(output)
        output = output + x
        output = torch.flatten(output,start_dim=1)
        a = output.size(1)
        output = self.asd(a,128,output)
        # output = self.downconv(torch.squeeze(output))

        return output


#  原版的MTAN注意力模块
class SelfAttention1(nn.Module):
    def __init__(self, in_channels):
        super(SelfAttention, self).__init__()
        self.query_conv = nn.Conv2d(in_channels, in_channels, kernel_size=1)
        self.key_conv = nn.Conv2d(in_channels, in_channels, kernel_size=1)
        self.value_conv = nn.Conv2d(in_channels, in_channels, kernel_size=1)

        self.relu = nn.ReLU()
        self.sigomoid = nn.Sigmoid()
        self.gamma = nn.Parameter(torch.zeros(1))

    def forward(self, x):
        batch_size, channels, width, height = x.size()
        proj_query = self.query_conv(x).view(batch_size, -1, width * height).permute(0, 2, 1)
        # proj_query = torch.relu(proj_query)
        # proj_query = torch.sigmoid(proj_query)
        proj_key = self.key_conv(x).view(batch_size, -1, width * height)
        attention = torch.bmm(proj_query, proj_key)
        attention = torch.relu(attention)
        attention = torch.sigmoid(attention)

        # 使用规则函数和 Sigmoid 的组合
        # attention = attention_rule * F.sigmoid(attention_sigmoid + energy)

        proj_value = self.value_conv(x).view(batch_size, -1, width * height)

        out = torch.bmm(proj_value, attention.permute(0, 2, 1))
        out = out.view(batch_size, channels, width, height)

        # out = self.gamma * out

        return out
#  改进的自注意力模块
class SelfAttention(nn.Module):
    def __init__(self, in_channels):
        super(SelfAttention, self).__init__()
        self.query_conv = nn.Conv2d(in_channels, in_channels, kernel_size=1)
        self.key_conv = nn.Conv2d(in_channels, in_channels, kernel_size=1)
        self.value_conv = nn.Conv2d(in_channels, in_channels, kernel_size=1)

        self.gamma = nn.Parameter(torch.zeros(1))

    def forward(self, x):
        batch_size, channels, width, height = x.size()

        # Project features to query, key, and value
        proj_query = self.query_conv(x).view(batch_size, -1, width * height)
        proj_key = self.key_conv(x).view(batch_size, -1, width * height)
        proj_value = self.value_conv(x).view(batch_size, -1, width * height)
        # 获取 key 的维度
        dk = proj_key.size(-1)
        # 缩放点积
        # Compute attention scores
        attention = torch.relu(torch.matmul(proj_query.permute(0, 2, 1), proj_key))
        attention = torch.nn.functional.softmax(attention, dim=-1)

        # Apply attention to values
        out = torch.matmul(proj_value, attention)
        out = out.view(batch_size, channels, width, height)

        # Scale and add residual connection
        out = out + x

        return out

class share_qureySA(nn.Module):
    def __init__(self, in_channels):
        super(share_qureySA, self).__init__()
        self.query_conv = nn.Linear(in_channels, in_channels)
        self.key_conv = nn.Linear(in_channels, in_channels)
        self.value_conv = nn.Linear(in_channels, in_channels)

        self.gamma = nn.Parameter(torch.zeros(1))

    def forward(self, x):
        batch_size, seq, inputdim = x.size()

        # Project features to query, key, and value
        proj_query = self.query_conv(x)
        proj_key = self.key_conv(x)
        proj_value = self.value_conv(x)
        # 获取 key 的维度
        dk = proj_key.size(-1)
        # 缩放点积
        # Compute attention scores
        # attention = torch.relu(torch.matmul(proj_query.permute(0, 2, 1), proj_key))
        attention = torch.nn.functional.softmax(torch.matmul(proj_query, proj_key.permute(0, 2, 1)), dim=-1)

        # Apply attention to values
        out = torch.matmul(attention, proj_value)

        # Scale and add residual connection
        out = out + x

        return out


class SpatialAttention(nn.Module):
    def __init__(self, in_channels):
        super(SpatialAttention, self).__init__()
        # 第一个卷积层，用于学习空间注意力的权重
        self.conv1 = nn.Conv2d(in_channels, in_channels, kernel_size=3, padding=1)
        # 第二个卷积层，用于将学习到的权重映射到 [0, 1] 范围
        self.conv2 = nn.Conv2d(in_channels, 1, kernel_size=3, padding=1)

    def forward(self, x):
        # 计算注意力权重
        att_weights = torch.relu(self.conv1(x)) # 使用ReLU激活函数增加非线性
        att_weights = torch.sigmoid(self.conv2(att_weights))  # 使用sigmoid函数归一化到 [0, 1] 范围
        # 将注意力权重应用到输入特征图上
        x = x * att_weights
        return x

class CAM(nn.Module):
    def __init__(self, in_channels, reduction_ratio=16):
        super(CAM, self).__init__()
        self.avg_pool = nn.AdaptiveAvgPool2d(1)
        self.max_pool = nn.AdaptiveMaxPool2d(1)
        self.fc = nn.Sequential(
            nn.Conv2d(in_channels, in_channels, 1, bias=False),
            nn.ReLU(),
            nn.Conv2d(in_channels, in_channels, 1, bias=False),
            nn.Sigmoid()
        )

    def forward(self, x):
        avg_out = self.avg_pool(x.float())
        avg_out = self.fc(avg_out)
        max_out = self.fc(self.max_pool(x.float()))
        out = avg_out + max_out

        return out
class SAM(nn.Module):
    def __init__(self, kernel_size=7):
        super(SAM, self).__init__()
        self.conv = nn.Conv2d(2, 1, kernel_size, padding=kernel_size // 2, bias=False)
        self.sigmoid = nn.Sigmoid()

    def forward(self, x):
        avg_out = torch.mean(x, dim=1, keepdim=True)
        max_out, _ = torch.max(x, dim=1, keepdim=True)
        x = torch.cat([avg_out, max_out], dim=1)
        x = self.sigmoid(self.conv(x.float()))
        return x
class CBAM(nn.Module):
    def __init__(self, in_channels, reduction_ratio=16, spatial_kernel_size=7):
        super(CBAM, self).__init__()
        self.channel_attention = CAM(in_channels, reduction_ratio)
        self.spatial_attention = SAM(spatial_kernel_size)
        self.ac = nn.Linear(7*7*14,128)

    def forward(self, x):
        x_out = x * self.channel_attention(x)
        x_out = x_out * self.spatial_attention(x_out)
        # x_out = torch.flatten(x_out,start_dim=1)
        # x_out = self.ac(x_out.float())
        return x_out + x
class SharedConvolutionalLayer(nn.Module):
    def __init__(self, in_channels, out_channels,cfg):
        super(SharedConvolutionalLayer, self).__init__()
        self.conv1 = nn.Conv2d(in_channels=in_channels,out_channels=out_channels,kernel_size=cfg["kernel_size"],stride=cfg["stride_cnn"])
        # self.conv2 = nn.Conv2d(in_channels=out_channels, out_channels=out_channels, kernel_size=1,stride=cfg["stride_cnn"],padding=1)
        self.drop = nn.Dropout(p=cfg["dropout_rate"])
        self.Rule = nn.ReLU()

    def forward(self, x):
        x = self.conv1(x)
        # x = self.conv2(x)
        x = self.drop(x)
        x = self.Rule(x)

        return x


class MLP(nn.Module):
    def __init__(self, input_size, hidden_size, output_size):
        super(MLP, self).__init__()
        self.fc1 = nn.Linear(input_size, hidden_size)
        self.fc2 = nn.Linear(hidden_size, output_size)

    def forward(self, x):
        out = torch.relu(self.fc1(x))
        out = self.fc2(out)
        return x + out



class MTANmodel(nn.Module):
    def __init__(self,cfg):
        super(MTANmodel, self).__init__()

        self.latn = ((2*cfg["spatial_offset"]+1)-1)//cfg["stride_cnn"]+1
        self.lonn = ((2*cfg["spatial_offset"]+1)-1)//cfg["stride_cnn"]+1
        # Module 1
        self.module1 = SharedConvolutionalLayer(in_channels=128,out_channels=cfg["hidden_size"],cfg=cfg)
        # self.attention1 = SelfAttention(in_channels=cfg["hidden_size"])
        # Module 2
        self.module2 = SharedConvolutionalLayer(in_channels=cfg["hidden_size"], out_channels=cfg["hidden_size"],cfg=cfg)
        # self.attention2 = SelfAttention(in_channels=cfg["hidden_size"])
        # Module 3
        # self.module3 = SharedConvolutionalLayer(in_channels=cfg["hidden_size"], out_channels=cfg["hidden_size"],cfg=cfg)
        # # self.attention3 = SelfAttention(in_channels=cfg["hidden_size"])

        self.lstm1= nn.LSTM(128, cfg["hidden_size"], batch_first=True)
        self.lstm2= nn.LSTM(128, cfg["hidden_size"], batch_first=True)
        self.maxpooling_layer = nn.MaxPool2d(kernel_size=3, stride=2)
        self.avgpooling_layer = nn.AvgPool2d(kernel_size=3, stride=2)
        self.residual_x = nn.Linear(14, cfg["hidden_size"])
        self.padding_x = nn.Linear(128, 256)
        self.fc = nn.Linear(128,128)

        self.cbam1 = CBAM(14)
        self.cbam2 = CBAM(128)
        self.head_layers = nn.ModuleList()
        self.att_layers = nn.ModuleList()
        self.lstm_layers1 = nn.ModuleList()
        self.lstm_layers2 = nn.ModuleList()
        self.convtran = nn.Conv2d(in_channels=14,out_channels=128,kernel_size=1)
        self.ConvLstm = nn.Conv2d(in_channels=98,out_channels=128,kernel_size=1)
        self.aerfa = nn.Parameter(torch.rand(1))
        self.gamma = nn.Parameter(torch.rand(1))

        self.share_aten =MultiHeadSelfAttention(cfg["hidden_size"] * 2,2,cfg["hidden_size"])
        # assign the weights for each task
        self.mpl = MLP(cfg["hidden_size"],cfg["hidden_size"] * 2 ,cfg["hidden_size"])
        # aten tower
        for i in range(cfg['num_repeat']):
            # self.atten = MultiHeadSelfAttention(cfg["hidden_size"],2,cfg["hidden_size"])
            self.atten = SpatialAttention(cfg["hidden_size"])
            self.att_layers.append(self.atten)

        for i in range(cfg['num_repeat']):
            # dense的时候 需要将数据变成拉成一条直线 所以是通道数256*长和宽
            self.head_layers.append(nn.Linear(128,1))

        # 直接将CNN的输出作为LSTM的输入
        # for i in range(cfg['num_repeat']):
        #     self.lstm_layers.append(nn.LSTM(cfg["hidden_size"], cfg["hidden_size"], batch_first=True))

        # 将原数据X进行残差连接至CNN的输出，融合成LSTM的输入
        for i in range(cfg['num_repeat']):
            self.lstm_layers1.append(nn.LSTM(14, cfg["hidden_size"], batch_first=True))
        for i in range(cfg['num_repeat']):
            self.lstm_layers2.append(nn.LSTM(142, cfg["hidden_size"], batch_first=True))

        self.drop = nn.Dropout(cfg['dropout_rate'])
    #     Transformer
        self.share_TF = TransformerEncoder(num_layers=2,inputsize=128,hidden_dim=cfg["hidden_size"],num_heads=2,pf_dim=cfg["hidden_size"]*2)
        self.task_TF = TransformerLayer_task(128,hidden_dim=cfg["hidden_size"],num_heads=2,pf_dim=cfg["hidden_size"]*2)
        self.Resnet = ResNet18()
        self.backbone = nn.Conv1d(in_channels=14,out_channels=cfg["hidden_size"],kernel_size=3)
        self.weights = torch.nn.Parameter(torch.ones(cfg["num_repeat"]).float())
        self.qureys_SA = share_qureySA(cfg["hidden_size"] * cfg["num_repeat"])

        self.task_SA = share_qureySA(cfg["hidden_size"])

    # 只将CNN的最后一天拼接至LSTM的输入中
    # def forward(self, x_cnn,x_lstm,aux,cfg):
    #     # x_cnn 128 68 7 7
    #     pred = []
    #     atten_list = []
    #     # lstm_output = []
    #     # Module 1
    #     # 首先第一步的输入数据要经过卷积层才能被第一步atten
    #     # 第一步attention是对原数据进行的，从此之后，根据任务数量N，得出了N个独特的attention后的值，每个值对应一个任务
    #     for i in range(len(self.att_layers)):
    #         # 0
    #         x_cnn[i] = self.convtran(x_cnn[i].float())
    #         atten_list.append(self.att_layers[i](x_cnn[i].float()))
    #         # x_cnn[i] = x_cnn[i] + atten_list[i]
    #
    #         # 1
    #         x_cnn[i] = self.module1(x_cnn[i].float())
    #         atten_list[i] = self.avgpooling_layer(atten_list[i])
    #         atten_list[i] = self.att_layers[i]((x_cnn[i] + atten_list[i]).float())
    #         # x_cnn[i] = x_cnn[i] + atten_list[i]
    #
    #         # 为了让原始数据拥有全局信息
    #         # x_cnn[i] = x_cnn[i] + x_
    #
    #         # x_ = self.maxpooling_layer(x_.float())
    #     # 128 128 3 3
    #     # Module 2
    #     # x = self.module2(x)
    #     # 经过第一个module后，原本的输入数据x 变成了N个attention输入，之后的module处理和attention处理都是处理这些，对应不同任务的attention值
    #     for i in range(len(self.att_layers)):
    #         # 2
    #         # x_ = self.att_layers[i](atten_list[i].float())
    #         x_cnn[i] = self.module2(x_cnn[i].float())
    #         atten_list[i] = self.avgpooling_layer(atten_list[i])
    #         # atten_list[i] = self.att_layers[i]((x_cnn[i] + atten_list[i]).float())
    #         # atten_list[i] = self.module2(atten_list[i].float())
    #
    #
    #         # 这里到底是*是+，没有明确。如果是*，会导致数据过小，而且使用*和+都很难保证能够获得很精准的得分，
    #         # 因为有可能数据本身比较大 虽然他与关键元素无关，但是+或*他的值都会很大
    #         # inputs_ = atten_list[i]+x_cnn[i]
    #         # atten_list[i] = self.att_layers[i](x_cnn[i].float())
    #         # atten_list[i] = self.avgpooling_layer(atten_list[i])
    #     # 128 128 1 1
    #
    #
    #     # # Global average pooling
    #     # x = x.mean(dim=[2, 3])
    #
    #     # MTL pred
    #     # 最后的dense层 是根据每个任务独立的attention数据输出
    #     for i in range(len(self.head_layers)):
    #         # print("aerfa",self.aerfa)
    #         # print("gamma",self.gamma)
    #         # x_ = self.att_layers[i](atten_list[i].float())
    #         # atten_list[i] = x_cnn[i]+x_
    #         # atten_list[i] = atten_list[i].reshape(atten_list[i].shape[0],1, -1)
    #         # x_cnn[i] = self.aerfa*atten_list[i] + self.gamma*x_cnn[i]
    #         x_cnn[i] = x_cnn[i].reshape(x_cnn[i].shape[0],-1)
    #
    #         # cnn output = (batch,128)
    #         # cnn_output = torch.unsqueeze(atten_list[i],1)
    #         cnn_output = x_cnn[i]
    #
    #         # 卷积的输出原本是将7天的特征拉成一天的图 这里又复制了7天 为了和lstm数据对齐
    #         # 方法一
    #         # cnn_output = cnn_output.unsqueeze(1)
    #         # cnn_output = cnn_output.repeat(1,7,1)
    #         # 方法二
    #         cnn_output = torch.cat([cnn_output.view(cnn_output.shape[0], 1, 128)] * cfg['seq_len'], dim=1)
    #         # cnn_output = torch.cat([cnn_output.view(cnn_output.shape[0], 1, 128)], dim=1)
    #         # cnn_output = cnn_output.reshape(cnn_output.shape[0],1,128)
    #
    #         # 由于卷积后的值与lstm的x输入相差太大 所以进行了最大最小归一化
    #         # min_val = torch.min(cnn_output)
    #         # max_val = torch.max(cnn_output)
    #         # cnn_output = (cnn_output - min_val) / (max_val - min_val)
    #
    #         # cnn output = (batch,7,128)  x_lstm (batch,7,14)
    #
    #         lstm_output1,_ = self.lstm_layers1[i](x_lstm[i].float())
    #
    #         # 将cnn输出和lstm输入进行拼接
    #         # lstm_input = torch.cat([x_lstm[i],cnn_output],dim=2)
    #
    #         # lstm_input = lstm_output1 * cnn_output
    #         res_x_ = self.residual_x(x_lstm[i].float())
    #         res_x = lstm_output1 + res_x_
    #         lstm_input = torch.cat([res_x,cnn_output],dim=2)
    #         lstm_output2,_ = self.lstm1(lstm_input.float())
    #         pred.append(self.head_layers[i](lstm_output2[:,-1,:]))
    #
    #     return pred
    #单独处理每一天
    # 将cnn的七天 分别拼接至LSTM输入的每一天
    # def forward(self, x_cnn, x_lstm, aux, cfg):
    #     device = torch.device(cfg['device']) if torch.cuda.is_available() else torch.device('cpu')
    #     pred = []
    #     for i in range(cfg['num_repeat']):
    #         lstm_input = torch.zeros((x_lstm[i].shape[0],cfg['seq_len'],256)).to(device)
    #         for day in range(cfg['seq_len']):
    #             x_c = x_cnn[i][:,day,:,:]
    #             x_c = self.convtran(x_c.float())
    #             x_a = self.att_layers[i](x_c.float())
    #             x_c = x_c + x_a
    #
    #             x_c = self.module1(x_c.float())
    #             x_a = self.att_layers[i](x_c.float())
    #             x_c = x_c + x_a
    #
    #             x_c = self.module2(x_c.float())
    #             x_a = self.att_layers[i](x_c.float())
    #             x_c = x_c + x_a
    #
    #             x_c = x_c.reshape(x_c.shape[0],-1)
    #
    #             lstm_output1, _ = self.lstm_layers1[i](x_lstm[i][:,day:day+1,:].float())
    #             res_x_ = self.residual_x(x_lstm[i][:,day:day+1,:].float())
    #             res_x = lstm_output1[:,-1,:] + res_x_[:,-1,:]
    #             combine = torch.cat([res_x,x_c],dim=1)
    #             lstm_input[:,day,:]  = combine
    #         lstm_output2,_ = self.lstm1(lstm_input.float())
    #         pred.append(self.head_layers[i](lstm_output2[:,-1,:]))
    #     return pred

    # cbam 和 多头注意力
    # def forward(self, x_cnn,x_lstm,aux,cfg):
    #     # x_cnn 128 68 7 7
    #     pred = []
    #     atten_list = []
    #     cbam_list = []
    #     cnn_globle =[]
    #     device = torch.device(cfg['device']) if torch.cuda.is_available() else torch.device('cpu')
    #     for i in range(len(self.att_layers)):
    #         # 0
    #         # cbam 提取全局
    #         # cbam_list.append(self.cbam1(x_cnn[i]))
    #         # 将lstm的特征融入进cnn模块
    #         # x_lstm[i] = x_lstm[i].reshape(x_lstm[i].shape[0],-1).unsqueeze(-1).unsqueeze(-1)
    #         # x_lstm[i] = self.ConvLstm(x_lstm[i])
    #         x_cnn[i] = self.convtran(x_cnn[i].float())
    #         cnn_globle.append(x_cnn[i])
    #         # x_cnn[i] = x_cnn[i] + x_lstm[i]
    #
    #         # atten_list.append(self.att_layers[i](x_cnn[i].float()))
    #         atten_list.append(self.cbam2(x_cnn[i].float()))
    #         # x_cnn[i] = self.aerfa * x_cnn[i] + self.gamma * atten_list[i]
    #         atten_list[i] = self.avgpooling_layer(atten_list[i])
    #     for i in range(len(self.att_layers)):
    #         # 1
    #         x_cnn[i] = self.module1(x_cnn[i].float())
    #         # 每一次卷积之后 会通过新的卷积数据得到新的注意力权重 但是这个权重会加上 avg后的上一层的注意力权重
    #         # 以此来强调 任务特定的注意力信息
    #         # atten_list[i] = self.att_layers[i](x_cnn[i].float()) + atten_list[i]
    #         atten_list[i] = self.cbam2((x_cnn[i] + atten_list[i]).float())
    #         # x_cnn[i] = x_cnn[i] + atten_list[i]
    #         atten_list[i] = self.avgpooling_layer(atten_list[i])
    #
    #         # 2
    #         x_cnn[i] = self.module2(x_cnn[i].float())
    #         atten_list[i] = self.cbam2((x_cnn[i] + atten_list[i]).float())
    #         # atten_list[i] = self.att_layers[i](x_cnn[i].float()) + atten_list[i]
    #         # atten_list[i] = self.module2(atten_list[i].float())
    #
    #     # MHS处理CNN共享信息
    #     con_aten = torch.cat(cnn_globle, axis=1)
    #     share_f = self.share_aten(con_aten.float())
    #     share_f = share_f.reshape(share_f.shape[0], -1)
    #     # for i in range(len(self.att_layers)):
    #     #     x_cnn[i] = x_cnn[i].squeeze()
    #     #     # atten_list[i] = atten_list[i].squeeze()
    #     # con_self = torch.cat(x_cnn, axis=1)
    #     # aten = torch.cat(atten_list, axis=1)
    #
    #     for i in range(len(self.att_layers)):
    #
    #
    #         # x_cnn[i] = torch.squeeze(x_cnn[i]) + torch.squeeze(cbam_list[i])
    #
    #         # x_cnn[i] = self.fc(x_cnn[i])
    #         # cnn_output = torch.cat([share_f,torch.squeeze(atten_list[i])],dim=1)
    #         cnn_output = share_f
    #         cnn_output = torch.cat([cnn_output.view(cnn_output.shape[0], 1, cnn_output.shape[1])] * cfg['seq_len'],
    #                                dim=1)
    #
    #         res_x_ , _= self.lstm2(x_lstm[i].float())
    #         res = self.residual_x(x_lstm[i].float())
    #         res_x_ = res_x_ + res
    #
    #         lstm_input = torch.cat([res_x_,cnn_output],dim=2)
    #         # lstm_output2,_ = self.lstm1(lstm_input.float())
    #
    #         pred.append(self.head_layers[i](lstm_input))
    #
    #     return pred


    # TF的应用

    def get_last_shared_layer(self):
        return self.lstm2

    def forward(self,noise, x_lstm, aux, cfg):
        pred = []
        q_shares = []
        # encode
        x_shape = x_lstm[0].shape
        intputs = x_lstm.copy()
        # noise_ = self.generate_custom_perlin_noise(x_shape)
        # noise_ = torch.tensor(noise_).to(intputs[0].device)
        # for i in range(cfg['num_repeat']):
        #     intputs[i] = intputs[i] + noise_
        for i in range(cfg['num_repeat']):
            tf_input = self.residual_x(intputs[i].float())
            tf_input = tf_input + noise
            x_tf, q_share = self.share_TF(cfg, tf_input.float())
            # x_tf = self.mpl(x_tf)
            q_shares.append(self.drop(q_share))

        q_share = torch.cat(q_shares,dim=2)
        q_share = self.qureys_SA(q_share)
        # q_share = self.qureys_SA_LN(q_share)
        # q_share = self.mpl(q_share)

        for i in range(cfg['num_repeat']):
            task_features = q_share[:,:,i * cfg['hidden_size']:(i+1)*cfg['hidden_size']]
            # task_features = self.mpl(task_features)

            # q是任务特定 k v使用共享
            # x_tf,k_share,v_share = self.share_TF(cfg,intputs[i].float())
            # q是共享的  k v使用任务特定
            intputs[i] = self.residual_x(intputs[i].float())
            intputs[i] = self.task_SA(intputs[i])
            x_task = self.task_TF(cfg,intputs[i].float(),task_features.float()) + intputs[i]
            # x_task = self.mpl(x_task)

            x_lstm1,_ = self.lstm1(x_task.float())
            x_lstm1 = self.drop(x_lstm1.float())
            x_lstm2,_ = self.lstm2(x_lstm1.float())
            # final = torch.cat([x_tf,x_ls],dim=2)
            # final =x_ls + x_tf
            # res = self.residual_x(intputs[i].float())
            # x_ls = x_ls + res
            # final = final +res
            pred.append(self.head_layers[i](x_lstm2[:,-1,:]))
        return pred

# res的应用
#     def forward(self, x_cnn, intputs, aux, cfg):
#         pred = []
#         for i in range(cfg['num_repeat']):
#             x_c = self.Resnet(x_cnn[i].float())
#             x_l,_ = self.lstm2(intputs[i].float())
#             # x_l,_ = self.lstm3(x_l)
#             # x_l,_ = self.lstm4(x_l)
#             final = torch.cat([x_l[:,-1,:],x_c],dim=1)
#             pred.append(self.head_layers[i](final))
#         return  pred