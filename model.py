
import torch.nn as nn

cfg_vgg6 = [64, 'M', 128, 'M', 256, 256, 'M']

def make_layers(cfg, batch_norm=False, activation_fn=nn.ReLU):
    layers = []
    in_channels = 3
    for v in cfg:
        if v == 'M':
            layers += [nn.MaxPool2d(kernel_size=2, stride=2)]
        else:
            conv2d = nn.Conv2d(in_channels, v, kernel_size=3, padding=1)
            if batch_norm:
                layers += [conv2d, nn.BatchNorm2d(v), activation_fn()]
            else:
                layers += [conv2d, activation_fn()]
            in_channels = v
    return nn.Sequential(*layers)

class VGG6(nn.Module):
    def __init__(self, cfg, num_classes=10, batch_norm=True, activation_fn=nn.ReLU):
        super(VGG6, self).__init__()
        self.features = make_layers(cfg, batch_norm, activation_fn)
        self.classifier = nn.Sequential(
            nn.Linear(256 * 4 * 4, 512),
            activation_fn(),
            nn.Linear(512, num_classes)
        )

    def forward(self, x):
        x = self.features(x)
        x = x.view(x.size(0), -1)
        return self.classifier(x)
