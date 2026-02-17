import json
from torchvision.models import ResNet50_Weights

class_index = ResNet50_Weights.IMAGENET1K_V1.meta["categories"]

# create index mapping
mapping = {}
for i, wnid in enumerate(class_index):
    mapping[str(i + 1)] = [i + 1, wnid]

with open("imagenet_class_index.txt", "w") as f:
    json.dump(mapping, f)
