import torch
from torchvision import datasets, transforms
import torchvision.models as models

# device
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

# dataset + loader (ONE BATCH ONLY)
dataset = datasets.ImageFolder(root="val_sorted", transform=transform)
loader = torch.utils.data.DataLoader(
    dataset, batch_size=4, shuffle=False
)

# load model
model = models.resnet50(weights=models.ResNet50_Weights.IMAGENET1K_V1)
model.eval().to(device)

# freeze
for p in model.parameters():
    p.requires_grad = False

# storage for activations
activations = {}

def hook_fn(name):
    def hook(model, input, output):
        activations[name] = output.detach()
    return hook

# register hooks
model.layer1.register_forward_hook(hook_fn("layer1"))
model.layer3.register_forward_hook(hook_fn("layer3"))
model.avgpool.register_forward_hook(hook_fn("avgpool"))

# take ONE batch
images, labels = next(iter(loader))
images = images.to(device)

# forward pass
with torch.no_grad():
    _ = model(images)

# inspect shapes
print("Batch size:", images.shape[0])
print("Layer1 shape:", activations["layer1"].shape)
print("Layer3 shape:", activations["layer3"].shape)
print("AvgPool shape:", activations["avgpool"].shape)
