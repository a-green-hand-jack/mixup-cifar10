#!/usr/bin/env python3
"""Reproducible CIFAR-10 ResNet18 ERM/Mixup experiment runner."""
import argparse, json, os, platform, random, tempfile, time
from pathlib import Path
import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
import torchvision
import torchvision.datasets as datasets
import torchvision.transforms as transforms
import models

def arguments():
    p = argparse.ArgumentParser()
    p.add_argument("--variant", required=True, choices=("erm", "mixup-alpha-1"))
    p.add_argument("--seed", required=True, type=int)
    p.add_argument("--epochs", default=200, type=int)
    p.add_argument("--batch-size", default=128, type=int)
    p.add_argument("--workers", default=8, type=int)
    p.add_argument("--preflight", action="store_true")
    p.add_argument("--dry-run", action="store_true")
    return p.parse_args()

def mixup(x, y, alpha):
    if alpha <= 0:
        return x, y, y, 1.0
    lam = float(np.random.beta(alpha, alpha))
    index = torch.randperm(x.size(0), device=x.device)
    return lam*x + (1-lam)*x[index], y, y[index], lam

def data_loaders(root, batch_size, workers):
    norm = transforms.Normalize((.4914,.4822,.4465),(.2023,.1994,.2010))
    train_tx = transforms.Compose([transforms.RandomCrop(32,padding=4), transforms.RandomHorizontalFlip(), transforms.ToTensor(), norm])
    test_tx = transforms.Compose([transforms.ToTensor(), norm])
    train = datasets.CIFAR10(root, train=True, download=False, transform=train_tx)
    test = datasets.CIFAR10(root, train=False, download=False, transform=test_tx)
    return (torch.utils.data.DataLoader(train,batch_size=batch_size,shuffle=True,num_workers=workers,pin_memory=True),
            torch.utils.data.DataLoader(test,batch_size=100,shuffle=False,num_workers=workers,pin_memory=True))

def evaluate(model, loader, criterion, device):
    model.eval(); loss_sum=0.; correct=total=0
    with torch.no_grad():
        for x,y in loader:
            x,y=x.to(device),y.to(device); output=model(x)
            loss_sum += criterion(output,y).item()*y.size(0)
            correct += output.argmax(1).eq(y).sum().item(); total += y.size(0)
    return 100.*correct/total, loss_sum/total

def emit(variant, seed, metrics, checkpoint):
    path=Path(os.environ["AXIOM_RESULT_PATH"]); path.parent.mkdir(parents=True,exist_ok=True)
    try:
        prior=json.loads(path.read_text()) if path.exists() else {}
    except (OSError,json.JSONDecodeError):
        prior={}
    if prior.get("transport") != "result.json-v1":
        prior={"transport":"result.json-v1","results":[],"artifacts":[],"environment":{}}
    results=[r for r in prior.get("results",[]) if (r.get("variant"),r.get("seed")) != (variant,seed)]
    results.append({"variant":variant,"seed":seed,**metrics})
    artifacts=[a for a in prior.get("artifacts",[]) if (a.get("variant"),a.get("seed")) != (variant,seed)]
    artifacts.append({"variant":variant,"seed":seed,"kind":"checkpoint","path":str(checkpoint)})
    environment=prior.get("environment") or {"transport":"axiom-environment-json-v1","python":platform.python_version(),"pytorch":torch.__version__,"torchvision":torchvision.__version__,"cuda":torch.version.cuda or "cpu"}
    payload={"transport":"result.json-v1","results":results,"artifacts":artifacts,"environment":environment}
    fd,tmp=tempfile.mkstemp(prefix=".axiom-result-",dir=path.parent)
    try:
        with os.fdopen(fd,"w") as f:
            json.dump(payload,f,sort_keys=True); f.flush(); os.fsync(f.fileno())
        os.replace(tmp,path)
    finally:
        if os.path.exists(tmp): os.unlink(tmp)
    print("AXIOM_METRICS: "+json.dumps({"variant":variant,**metrics},sort_keys=True))

def main():
    args=arguments(); random.seed(args.seed); np.random.seed(args.seed); torch.manual_seed(args.seed)
    if torch.cuda.is_available(): torch.cuda.manual_seed_all(args.seed)
    preflight=args.preflight or args.dry_run
    device=torch.device("cpu" if preflight else ("cuda" if torch.cuda.is_available() else "cpu"))
    started=time.monotonic(); model=models.ResNet18().to(device); criterion=nn.CrossEntropyLoss()
    alpha=0. if args.variant=="erm" else 1.
    if preflight:
        model.eval()
        with torch.no_grad():
            x=torch.randn(2,3,32,32,device=device); y=torch.tensor([0,1],device=device)
            x,left,right,lam=mixup(x,y,alpha); output=model(x)
            test_loss=float((lam*criterion(output,left)+(1-lam)*criterion(output,right)).item())
            accuracy=float(100.*output.argmax(1).eq(y).float().mean().item())
    else:
        train_loader,test_loader=data_loaders(os.environ["AXIOM_DATASET_DIR"],args.batch_size,args.workers)
        optimizer=optim.SGD(model.parameters(),lr=.1,momentum=.9,weight_decay=1e-4)
        for epoch in range(args.epochs):
            model.train()
            if epoch in (100,150):
                for group in optimizer.param_groups: group["lr"]*=.1
            for x,y in train_loader:
                x,y=x.to(device),y.to(device); x,left,right,lam=mixup(x,y,alpha)
                optimizer.zero_grad(set_to_none=True); output=model(x)
                loss=lam*criterion(output,left)+(1-lam)*criterion(output,right)
                loss.backward(); optimizer.step()
        accuracy,test_loss=evaluate(model,test_loader,criterion,device)
    checkpoint_dir=Path(os.environ.get("AXIOM_CHECKPOINT_DIR","checkpoints")); checkpoint_dir.mkdir(parents=True,exist_ok=True)
    checkpoint=checkpoint_dir/f"{args.variant}-seed-{args.seed}.pt"
    torch.save({"variant":args.variant,"seed":args.seed,"model_state_dict":model.state_dict()},checkpoint)
    metrics={"test_accuracy":accuracy,"test_loss":test_loss,"wall_time_seconds":float(time.monotonic()-started),"peak_vram_bytes":int(torch.cuda.max_memory_allocated() if device.type=="cuda" else 0)}
    emit(args.variant,args.seed,metrics,checkpoint)

if __name__ == "__main__": main()
