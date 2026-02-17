import torch
import h5py
from torchvision import datasets, transforms
import torchvision.models as models
from tqdm import tqdm

# -------------------------
# Configuration
# -------------------------
BATCH_SIZE = 64
HDF5_FILE = "imagenet_representations.h5"

device = torch.device("cpu")

# -------------------------
# Preprocessing
# -------------------------
transform = transforms.Compose([
    transforms.Resize(256),
    transforms.CenterCrop(224),
    transforms.ToTensor(),
    transforms.Normalize(
        mean=[0.485, 0.456, 0.406],
        std=[0.229, 0.224, 0.225]
    )
])

# -------------------------
# Dataset & Loader
# -------------------------
dataset = datasets.ImageFolder("val_sorted", transform=transform)
loader = torch.utils.data.DataLoader(
    dataset,
    batch_size=BATCH_SIZE,
    shuffle=False,
    num_workers=0
)


num_samples = len(dataset)

# -------------------------
# Model
# -------------------------
model = models.resnet50(weights=models.ResNet50_Weights.IMAGENET1K_V1)
model.eval().to(device)
for p in model.parameters():
    p.requires_grad = False

# -------------------------
# Hook storage
# -------------------------
activations = {}

def hook_fn(name):
    def hook(m, i, o):
        activations[name] = o.detach()
    return hook

model.layer1.register_forward_hook(hook_fn("layer1"))
model.layer3.register_forward_hook(hook_fn("layer3"))
model.avgpool.register_forward_hook(hook_fn("avgpool"))

# -------------------------
# HDF5 setup
# -------------------------
h5f = h5py.File(HDF5_FILE, "w")

dset_l1 = h5f.create_dataset(
    "layer1", shape=(num_samples, 256), dtype="float32"
)
dset_l3 = h5f.create_dataset(
    "layer3", shape=(num_samples, 1024), dtype="float32"
)
dset_late = h5f.create_dataset(
    "avgpool", shape=(num_samples, 2048), dtype="float32"
)
dset_labels = h5f.create_dataset(
    "labels", shape=(num_samples,), dtype="int64"
)

# -------------------------
# Extraction loop
# -------------------------
idx = 0

with torch.no_grad():
    for images, labels in tqdm(loader, desc="Extracting representations"):
        images = images.to(device)
        batch_size = images.size(0)

        _ = model(images)

        # flatten representations
        z1 = activations["layer1"].mean(dim=(2, 3)).cpu().numpy()
        z3 = activations["layer3"].mean(dim=(2, 3)).cpu().numpy()
        zl = activations["avgpool"].view(batch_size, -1).cpu().numpy()

        # write to disk
        dset_l1[idx:idx + batch_size] = z1
        dset_l3[idx:idx + batch_size] = z3
        dset_late[idx:idx + batch_size] = zl
        dset_labels[idx:idx + batch_size] = labels.numpy()

        idx += batch_size

h5f.close()

print("Extraction completed successfully.")
