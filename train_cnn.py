"""Deepfake CNN ko dobara fine-tune karo taaki JPEG / resize / crop se jawab na palte.
Data:  DATA/train/{fake,real}  aur  DATA/valid/{fake,real}
Chalao:  python train_cnn.py DATA --epochs 5
Fake folder me alag-alag generators (StyleGAN, Stable Diffusion, Midjourney...) aur real me apne webcam frames daalo."""
import argparse, io, os, random
import torch
from PIL import Image, ImageFilter
from torch.utils.data import DataLoader
from torchvision import datasets, transforms
from ml.defs import CNNModel, norm, tf_eval

HERE = os.path.dirname(os.path.abspath(__file__))


def degrade(img):
    if random.random() < 0.5:
        s = random.randint(96, 512)
        img = img.resize((s, s), random.choice([Image.BILINEAR, Image.BICUBIC, Image.LANCZOS]))
    if random.random() < 0.3:
        img = img.filter(ImageFilter.GaussianBlur(random.uniform(0.3, 1.5)))
    if random.random() < 0.7:
        b = io.BytesIO()
        img.save(b, "JPEG", quality=random.randint(40, 95))
        img = Image.open(b).convert("RGB")
    return img


tf_train = transforms.Compose([
    transforms.Lambda(degrade),
    transforms.RandomResizedCrop(224, scale=(0.7, 1.0), ratio=(0.9, 1.1)),
    transforms.RandomHorizontalFlip(),
    transforms.ColorJitter(0.2, 0.2, 0.2),
    transforms.ToTensor(),
    norm,
])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("data")
    ap.add_argument("--epochs", type=int, default=5)
    ap.add_argument("--batch", type=int, default=32)
    ap.add_argument("--lr", type=float, default=1e-4)
    ap.add_argument("--out", default=os.path.join(HERE, "ml", "deepfake_model_v2.pth"))
    a = ap.parse_args()
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    tr = datasets.ImageFolder(os.path.join(a.data, "train"), tf_train)
    va = datasets.ImageFolder(os.path.join(a.data, "valid"), tf_eval)
    assert tr.classes == va.classes == ["fake", "real"], "folders ka naam 'fake' aur 'real' hona chahiye"
    trl = DataLoader(tr, a.batch, shuffle=True, num_workers=2)
    val = DataLoader(va, a.batch, num_workers=2)
    model = CNNModel()
    model.load_state_dict(torch.load(os.path.join(HERE, "ml", "deepfake_model.pth"), map_location="cpu", weights_only=True))
    model.to(dev)
    opt = torch.optim.AdamW(model.parameters(), lr=a.lr)
    counts = torch.bincount(torch.tensor(tr.targets), minlength=2).float()
    loss_fn = torch.nn.CrossEntropyLoss(weight=(counts.sum() / (2 * counts)).to(dev))
    best = 0.0
    for ep in range(a.epochs):
        model.train()
        for x, y in trl:
            opt.zero_grad()
            loss_fn(model(x.to(dev)), y.to(dev)).backward()
            opt.step()
        model.eval()
        hit, tot = torch.zeros(2), torch.zeros(2)
        with torch.no_grad():
            for x, y in val:
                p = model(x.to(dev)).argmax(1).cpu()
                for c in (0, 1):
                    tot[c] += (y == c).sum()
                    hit[c] += ((y == c) & (p == c)).sum()
        acc = (hit / tot.clamp(min=1)).tolist()
        score = sum(acc) / 2
        print("epoch %d  fake %.3f  real %.3f" % (ep + 1, *acc))
        if score > best:
            best = score
            torch.save(model.state_dict(), a.out)
    print("best balanced accuracy %.3f -> %s (pasand aaye to deepfake_model.pth se badlo)" % (best, a.out))


if __name__ == "__main__":
    main()
