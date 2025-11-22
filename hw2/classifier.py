import torch
import torch.nn as nn

class BasicBlock(nn.Module):
    def __init__(self, in_channels, out_channels, stride):
        super(BasicBlock, self).__init__()
        self.conv1 = nn.Conv2d(in_channels=in_channels, out_channels=out_channels, kernel_size=3, padding=1, stride=stride)
        self.bn1_relu = nn.Sequential(
            nn.BatchNorm2d(out_channels),
            nn.ReLU()
        )
        self.conv2 = nn.Conv2d(in_channels=out_channels, out_channels=out_channels, kernel_size=3, padding=1, stride=1)
        self.bn2 = nn.BatchNorm2d(out_channels)
        self.shortcut = nn.Sequential()
        if stride!=1 or in_channels!=out_channels:
            self.shortcut = nn.Sequential(
                nn.Conv2d(in_channels, out_channels, 1, stride, 0),  # 一个1*1的卷积
                nn.BatchNorm2d(out_channels)                
            )
        self.relu2 = nn.ReLU()

    def forward(self, x):
        identity = x
        output = self.conv1(x)
        output = self.bn1_relu(output)
        output = self.conv2(output)
        output = self.bn2(output)
        # 加上residual的东西
        output = output + self.shortcut(identity)
        output = self.relu2(output)
        return output
        

class Classifier(nn.Module):
    def __init__(self, input_dim=3, output_dim=10, hidden_dim=64):
        super(Classifier, self).__init__()

        self.block = BasicBlock
        self.conv1 = nn.Sequential(
            nn.Conv2d(in_channels=input_dim, 
                                     out_channels=hidden_dim, 
                                     kernel_size=3,
                                     padding=1,
                                     stride=1),
            nn.BatchNorm2d(hidden_dim),
            nn.ReLU(),
        )
        self.in_channels = hidden_dim
        self.stage1 = self.build_layer(self.block, hidden_dim*2, num_blocks=2, stride=1)
        self.stage2 = self.build_layer(self.block, hidden_dim*4, num_blocks=2, stride=2)
        self.stage3 = self.build_layer(self.block, hidden_dim*8, num_blocks=2, stride=2)
        self.stage4 = self.build_layer(self.block, hidden_dim*16, num_blocks=2, stride=2)
        self.pool = nn.AdaptiveAvgPool2d((1, 1))
        self.classifier_head = nn.Linear(hidden_dim*16, output_dim)
        


    def build_layer(self, block, out_channels, num_blocks, stride):
        # 每个layer就是一堆basicblock堆起来，区别是第一个要stride设置成传参的stride，其他stride都是1
        strides = [stride] + [1] * (num_blocks - 1)
        layers = []
        for s in strides:
            layers.append(block(self.in_channels, out_channels, s))
            self.in_channels = out_channels
        return nn.Sequential(*layers)

    def forward(self, x):
        # x: [B, 3, 32, 32]
        out = self.conv1(x)
        # [B, hidden_dim, 32, 32] 
        out = self.stage1(out)
        # [B, hidden_dim*2, 32, 32] 
        out = self.stage2(out)
        # [B, hidden_dim*4, 16, 16]
        out = self.stage3(out)
        # [B, hidden_dim*8, 8, 8]
        out = self.stage4(out)
        # [B, hidden_dim*16, 4, 4]
        out = self.pool(out)
        # [B, hidden_dim*16, 1, 1]
        out = out.view(out.size(0), -1)
        # [B, hidden_dim*16]
        out = self.classifier_head(out)
        # [B, output_dim]
        return out