import h5py

with h5py.File("imagenet_representations.h5", "r") as f:
    print("Keys:", list(f.keys()))
    print("Layer1 shape:", f["layer1"].shape)
    print("Layer3 shape:", f["layer3"].shape)
    print("AvgPool shape:", f["avgpool"].shape)
    print("Labels shape:", f["labels"].shape)

    # quick sanity check
    print("Layer1 sample mean:", f["layer1"][0].mean())
    print("Layer3 sample mean:", f["layer3"][0].mean())
    print("AvgPool sample mean:", f["avgpool"][0].mean())
