"""视觉特征与自身按键状态分别编码；动作仍由PPO策略学习选择。"""
import torch
from torch import nn
from stable_baselines3.common.torch_layers import BaseFeaturesExtractor


class ContextCNN(BaseFeaturesExtractor):
    """小卷积核逐层提取图像，再拼接上一动作one-hot给策略/价值网络。"""
    def __init__(self, observation_space, image_channels=4):
        # SB3已将uint8归一化。只把前image_channels通道送卷积，后面是常量动作平面。
        memory_channels=observation_space.shape[0]-image_channels
        if image_channels<1 or memory_channels<0:
            raise ValueError('图像与按键通道配置不正确')
        super().__init__(observation_space,features_dim=512+memory_channels)
        self.image_channels=image_channels
        layers=[]
        channels=image_channels
        # 参考vietnh1009的小卷积核/逐层下采样思路，独立实现并保留SB3接口。
        for _ in range(4):
            layers.extend([nn.Conv2d(channels,32,kernel_size=3,stride=2,padding=1),nn.ReLU()])
            channels=32
        self.vision=nn.Sequential(*layers,nn.Flatten())
        with torch.no_grad():
            size=self.vision(torch.zeros(1,image_channels,*observation_space.shape[1:])).shape[1]
        self.projection=nn.Sequential(nn.Linear(size,512),nn.ReLU())

    def forward(self,observations):
        # 图像输出512维，动作平面取任一点即得one-hot；拼接后由策略/价值MLP组合。
        # 输出维数=512+动作数；当前nature主线不会调用本类。
        image=self.projection(self.vision(observations[:,:self.image_channels]))
        previous_action=observations[:,self.image_channels:,0,0]
        return torch.cat([image,previous_action],dim=1)
