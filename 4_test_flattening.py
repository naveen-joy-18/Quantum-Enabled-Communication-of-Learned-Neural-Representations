import torch
from torchvision import datasets, transforms
import torchvision.models as models

device = torch.device("cpu")

# preprocessing
transform = transforms.Compose([
    transforms.Resize(256),
    transforms.CenterCrop(224),
    transforms.ToTensor(),
    transforms.Normalize(
        mean=[0.485, 0.456, 0.406],
        std=[0.229, 0.224, 0.225]
    )
])

dataset = datasets.ImageFolder("val_sorted", transform=transform)
loader = torch.utils.data.DataLoader(dataset, batch_size=4, shuffle=False)

model = models.resnet50(weights=models.ResNet50_Weights.IMAGENET1K_V1)
model.eval().to(device)
for p in model.parameters():
    p.requires_grad = False

activations = {}

def hook_fn(name):
    def hook(m, i, o):
        activations[name] = o.detach()
    return hook

model.layer1.register_forward_hook(hook_fn("layer1"))
model.layer3.register_forward_hook(hook_fn("layer3"))
model.avgpool.register_forward_hook(hook_fn("avgpool"))

images, labels = next(iter(loader))
images = images.to(device)

with torch.no_grad():
    _ = model(images)

# flattening
z1 = activations["layer1"].mean(dim=(2, 3))   # [B, 256]
z3 = activations["layer3"].mean(dim=(2, 3))   # [B, 1024]
zl = activations["avgpool"].view(images.size(0), -1)  # [B, 2048]

print("Flattened shapes:")
print("Layer1:", z1.shape)
print("Layer3:", z3.shape)
print("AvgPool:", zl.shape)
