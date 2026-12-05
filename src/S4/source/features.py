"""Extract first, second, and radial fourth-order statistics from frozen residual stages."""

from pathlib import Path
import argparse, struct, hashlib, time
import numpy as np
import torch
from torchvision.models import resnet18


def matrix(path):
    with open(path, "rb") as f:
        magic, n = struct.unpack("<ii", f.read(8))
        shape = struct.unpack("<" + "i" * max(n, 3), f.read(4 * max(n, 3)))[:n]
        offset = f.tell()
    return np.memmap(
        path,
        mode="r",
        dtype={0x1E3D4C55: "u1", 0x1E3D4C54: "<i4"}[magic],
        shape=shape,
        offset=offset,
    )


def pool(x):
    x = x.to(torch.float64)
    regions = [
        x[:, :, r : r + x.size(2) // 2, c : c + x.size(3) // 2]
        for r in (0, x.size(2) // 2)
        for c in (0, x.size(3) // 2)
    ]
    batch = torch.stack(regions, dim=1).flatten(3)
    means = batch.mean(-1)
    center = batch - means[:, :, :, None]
    squares = center.square()
    sd = squares.mean(-1).sqrt()
    q = squares.mean(2)
    mq = q.mean(-1)
    ratio = q.square().mean(-1) / (mq.square().clamp_min(1e-30))
    z = torch.where(mq > 1e-14, ratio.clamp_min(1).log(), 0.0)
    return torch.cat((means, sd), dim=2).flatten(1), z


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("data", type=Path)
    p.add_argument("out", type=Path)
    p.add_argument("--threads", type=int, default=5)
    a = p.parse_args()
    a.out.mkdir(exist_ok=True, parents=True)
    torch.set_num_threads(a.threads)
    torch.set_num_interop_threads(1)
    torch.use_deterministic_algorithms(True)
    torch.backends.mkldnn.enabled = True
    weights = a.data / "resnet18-f37072fd.pth"
    assert hashlib.sha256(weights.read_bytes()).hexdigest().startswith("f37072fd")
    net = resnet18(weights=None).eval()
    net.load_state_dict(torch.load(weights, map_location="cpu", weights_only=True))
    dev = next(net.parameters()).device
    mean = torch.tensor([0.485, 0.456, 0.406]).view(1, 3, 1, 1)
    std = torch.tensor([0.229, 0.224, 0.225]).view(1, 3, 1, 1)
    start = time.monotonic()
    for tag in ("train", "test"):
        ims = matrix(a.data / (tag + "_dat.mat"))
        lab = matrix(a.data / (tag + "_cat.mat")).reshape(-1)
        info = matrix(a.data / (tag + "_info.mat"))
        take = np.where((info[:, 1] % 2 == 0) & (info[:, 2] % 4 == 0))[0]
        assert len(take) == 6750
        for cam in [0] if tag == "train" else [0, 1]:
            target = a.out / f"{tag}_c{cam}.npz"
            if target.is_file():
                continue
            all_l = []
            all_z = []
            with torch.inference_mode():
                for batch in np.array_split(take, (len(take) + 47) // 48):
                    rgb = (
                        torch.from_numpy(np.ascontiguousarray(ims[batch, cam]))[:, None].float()
                        / 255
                        - mean
                    ) / std
                    a1 = net.layer1(net.maxpool(net.relu(net.bn1(net.conv1(rgb)))))
                    a2 = net.layer2(a1)
                    q1, z1 = pool(a1)
                    q2, z2 = pool(a2)
                    all_l.append(torch.cat((q1, q2), 1).numpy().astype("float32"))
                    all_z.append(torch.cat((z1, z2), 1).numpy().astype("float32"))
            np.savez_compressed(
                target,
                low=np.concatenate(all_l),
                tail=np.concatenate(all_z),
                label=lab[take].astype("i2"),
                info=np.asarray(info[take], dtype="i2"),
                frame=take.astype("i4"),
            )
            print(
                target.name,
                len(take),
                np.concatenate(all_l).shape,
                "seconds",
                round(time.monotonic() - start, 1),
                flush=True,
            )


if __name__ == "__main__":
    main()
