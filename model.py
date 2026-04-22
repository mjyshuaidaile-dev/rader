# LSTM时序预测模型
import torch
import torch.nn as nn
import torch.nn.functional as F
import config

class ConvLSTMCell(nn.Module):
    """卷积LSTM单元，用于处理空间-时间数据"""
    
    def __init__(self, input_channels, hidden_channels, kernel_size):
        super(ConvLSTMCell, self).__init__()
        
        self.input_channels = input_channels
        self.hidden_channels = hidden_channels
        self.kernel_size = kernel_size
        padding = kernel_size // 2
        
        # 输入门、遗忘门、输出门、候选记忆的卷积层
        self.conv = nn.Conv2d(
            in_channels=input_channels + hidden_channels,
            out_channels=4 * hidden_channels,
            kernel_size=kernel_size,
            padding=padding,
            bias=True
        )
    
    def forward(self, x, hidden_state):
        h_cur, c_cur = hidden_state
        
        # 拼接输入和隐藏状态
        combined = torch.cat([x, h_cur], dim=1)
        
        # 通过卷积层
        combined_conv = self.conv(combined)
        
        # 分离四个门
        cc_i, cc_f, cc_o, cc_g = torch.split(combined_conv, self.hidden_channels, dim=1)
        
        # 应用激活函数
        i = torch.sigmoid(cc_i)  # 输入门
        f = torch.sigmoid(cc_f)  # 遗忘门
        o = torch.sigmoid(cc_o)  # 输出门
        g = torch.tanh(cc_g)     # 候选记忆
        
        # 更新细胞状态和隐藏状态
        c_next = f * c_cur + i * g
        h_next = o * torch.tanh(c_next)
        
        return h_next, c_next
    
    def init_hidden(self, batch_size, image_size):
        height, width = image_size
        return (
            torch.zeros(batch_size, self.hidden_channels, height, width, device=self.conv.weight.device),
            torch.zeros(batch_size, self.hidden_channels, height, width, device=self.conv.weight.device)
        )


class RadarLSTMPredictor(nn.Module):
    """雷达信号LSTM预测模型"""
    
    def __init__(self, input_channels=1, hidden_channels=64, num_layers=2, 
                 output_frames=3, kernel_size=3, dropout=0.2):
        super(RadarLSTMPredictor, self).__init__()
        
        self.input_channels = input_channels
        self.hidden_channels = hidden_channels
        self.num_layers = num_layers
        self.output_frames = output_frames
        
        # 编码器：多层ConvLSTM
        self.encoder_cells = nn.ModuleList([
            ConvLSTMCell(
                input_channels if i == 0 else hidden_channels,
                hidden_channels,
                kernel_size
            ) for i in range(num_layers)
        ])
        
        # 解码器：多层ConvLSTM
        self.decoder_cells = nn.ModuleList([
            ConvLSTMCell(
                hidden_channels,
                hidden_channels,
                kernel_size
            ) for i in range(num_layers)
        ])
        
        # 输出层
        self.output_conv = nn.Conv2d(hidden_channels, input_channels, kernel_size=1)
        
        # Dropout
        self.dropout = nn.Dropout2d(dropout)
        
    def forward(self, x, future_steps=None):
        """
        Args:
            x: 输入序列 (batch, seq_len, channels, height, width)
            future_steps: 预测未来的步数
        
        Returns:
            predictions: 预测序列 (batch, future_steps, channels, height, width)
        """
        batch_size, seq_len, _, height, width = x.size()
        
        if future_steps is None:
            future_steps = self.output_frames
        
        # 初始化隐藏状态
        encoder_states = []
        for cell in self.encoder_cells:
            encoder_states.append(cell.init_hidden(batch_size, (height, width)))
        
        # 编码阶段：处理输入序列
        for t in range(seq_len):
            x_t = x[:, t]
            
            for layer_idx, cell in enumerate(self.encoder_cells):
                h, c = encoder_states[layer_idx]
                h, c = cell(x_t if layer_idx == 0 else h_prev, (h, c))
                encoder_states[layer_idx] = (h, c)
                h_prev = self.dropout(h) if layer_idx < self.num_layers - 1 else h
        
        # 解码阶段：预测未来序列
        decoder_states = encoder_states
        predictions = []
        
        # 使用最后一个编码器输出作为解码器的初始输入
        decoder_input = encoder_states[-1][0]
        
        for t in range(future_steps):
            for layer_idx, cell in enumerate(self.decoder_cells):
                h, c = decoder_states[layer_idx]
                h, c = cell(decoder_input if layer_idx == 0 else h_prev, (h, c))
                decoder_states[layer_idx] = (h, c)
                h_prev = self.dropout(h) if layer_idx < self.num_layers - 1 else h
            
            # 生成输出
            output = self.output_conv(decoder_states[-1][0])
            predictions.append(output)
            
            # 使用当前输出作为下一步的输入
            decoder_input = decoder_states[-1][0]
        
        # 堆叠预测结果
        predictions = torch.stack(predictions, dim=1)
        
        return predictions
    
    def predict_with_uncertainty(self, x, num_samples=10):
        """使用Monte Carlo Dropout估计不确定性"""
        self.train()  # 启用dropout
        
        predictions = []
        for _ in range(num_samples):
            with torch.no_grad():
                pred = self.forward(x)
                predictions.append(pred)
        
        predictions = torch.stack(predictions)
        
        # 计算均值和标准差
        mean_pred = predictions.mean(dim=0)
        std_pred = predictions.std(dim=0)
        
        self.eval()
        
        return mean_pred, std_pred


class ImprovedRadarLSTMPredictor(nn.Module):
    """
    改进版 ConvLSTM：解码端采用残差预测 y_t = clip(x_T + delta_t(h_t), 0, 1)，
    其中 x_T 为输入序列末帧，各预测步共用同一参考（解码器隐藏状态仍按步递推）。

    说明：若用「上一时刻预测」作为残差基准（base = out_{t-1}），一旦某步被 clip 成全零，
    下一步 base 全零易导致 delta 全负、长期 stuck 在全零输出，并非单纯训练轮数问题。
    固定相对末帧的残差可避免该自回归塌陷。
    """

    def __init__(self, input_channels=1, hidden_channels=64, num_layers=2,
                 output_frames=3, kernel_size=3, dropout=0.2):
        super(ImprovedRadarLSTMPredictor, self).__init__()

        self.input_channels = input_channels
        self.hidden_channels = hidden_channels
        self.num_layers = num_layers
        self.output_frames = output_frames

        self.encoder_cells = nn.ModuleList([
            ConvLSTMCell(
                input_channels if i == 0 else hidden_channels,
                hidden_channels,
                kernel_size
            ) for i in range(num_layers)
        ])

        self.decoder_cells = nn.ModuleList([
            ConvLSTMCell(
                hidden_channels,
                hidden_channels,
                kernel_size
            ) for i in range(num_layers)
        ])

        self.output_conv = nn.Conv2d(hidden_channels, input_channels, kernel_size=1)
        self.dropout = nn.Dropout2d(dropout)

    def forward(self, x, future_steps=None):
        batch_size, seq_len, _, height, width = x.size()

        if future_steps is None:
            future_steps = self.output_frames

        encoder_states = []
        for cell in self.encoder_cells:
            encoder_states.append(cell.init_hidden(batch_size, (height, width)))

        for t in range(seq_len):
            x_t = x[:, t]
            for layer_idx, cell in enumerate(self.encoder_cells):
                h, c = encoder_states[layer_idx]
                h, c = cell(x_t if layer_idx == 0 else h_prev, (h, c))
                encoder_states[layer_idx] = (h, c)
                h_prev = self.dropout(h) if layer_idx < self.num_layers - 1 else h

        decoder_states = encoder_states
        predictions = []
        decoder_input = encoder_states[-1][0]
        last_frame = x[:, -1]

        for t in range(future_steps):
            for layer_idx, cell in enumerate(self.decoder_cells):
                h, c = decoder_states[layer_idx]
                h, c = cell(decoder_input if layer_idx == 0 else h_prev, (h, c))
                decoder_states[layer_idx] = (h, c)
                h_prev = self.dropout(h) if layer_idx < self.num_layers - 1 else h

            delta = self.output_conv(decoder_states[-1][0])
            out = torch.clamp(last_frame + delta, 0.0, 1.0)
            predictions.append(out)
            decoder_input = decoder_states[-1][0]

        predictions = torch.stack(predictions, dim=1)
        return predictions

    def predict_with_uncertainty(self, x, num_samples=10):
        self.train()
        predictions = []
        for _ in range(num_samples):
            with torch.no_grad():
                pred = self.forward(x)
                predictions.append(pred)
        predictions = torch.stack(predictions)
        mean_pred = predictions.mean(dim=0)
        std_pred = predictions.std(dim=0)
        self.eval()
        return mean_pred, std_pred


class MultiChannelRadarPredictor(nn.Module):
    """多通道雷达信号联合预测模型"""
    
    def __init__(self, num_channels=1, hidden_channels=64, num_layers=2, 
                 output_frames=3, kernel_size=3, dropout=0.2):
        super(MultiChannelRadarPredictor, self).__init__()
        
        self.num_channels = num_channels
        
        # 为每个通道创建独立的特征提取器
        self.channel_encoders = nn.ModuleList([
            nn.Sequential(
                nn.Conv2d(1, hidden_channels // 2, kernel_size=3, padding=1),
                nn.ReLU(),
                nn.Conv2d(hidden_channels // 2, hidden_channels // 2, kernel_size=3, padding=1),
                nn.ReLU()
            ) for _ in range(num_channels)
        ])
        
        # 通道融合层
        self.channel_fusion = nn.Conv2d(
            hidden_channels // 2 * num_channels, 
            hidden_channels, 
            kernel_size=1
        )
        
        # 主预测网络
        self.predictor = RadarLSTMPredictor(
            input_channels=hidden_channels,
            hidden_channels=hidden_channels,
            num_layers=num_layers,
            output_frames=output_frames,
            kernel_size=kernel_size,
            dropout=dropout
        )
        
        # 输出分离层
        self.output_split = nn.Conv2d(hidden_channels, num_channels, kernel_size=1)
    
    def forward(self, x):
        """
        Args:
            x: 输入 (batch, seq_len, num_channels, height, width)
        """
        batch_size, seq_len, num_channels, height, width = x.size()
        
        # 处理每个时间步
        encoded_sequence = []
        for t in range(seq_len):
            # 对每个通道进行编码
            channel_features = []
            for ch in range(num_channels):
                feat = self.channel_encoders[ch](x[:, t, ch:ch+1])
                channel_features.append(feat)
            
            # 融合通道特征
            fused = torch.cat(channel_features, dim=1)
            fused = self.channel_fusion(fused)
            encoded_sequence.append(fused)
        
        # 堆叠时间序列
        encoded_sequence = torch.stack(encoded_sequence, dim=1)
        
        # 预测
        predictions = self.predictor(encoded_sequence)
        
        # 分离输出通道
        batch_size, pred_len, _, height, width = predictions.size()
        predictions = predictions.view(batch_size * pred_len, -1, height, width)
        predictions = self.output_split(predictions)
        predictions = predictions.view(batch_size, pred_len, num_channels, height, width)
        
        return predictions

if __name__ == "__main__":
    # 测试模型
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = RadarLSTMPredictor(
        input_channels=1,
        hidden_channels=64,
        num_layers=2,
        output_frames=3
    ).to(device)
    
    # 测试输入
    x = torch.randn(4, 10, 1, 128, 128).to(device)
    output = model(x)
    print(f"输入形状: {x.shape}")
    print(f"输出形状: {output.shape}")
    
    # 测试不确定性估计
    mean, std = model.predict_with_uncertainty(x, num_samples=5)
    print(f"均值形状: {mean.shape}")
    print(f"标准差形状: {std.shape}")
