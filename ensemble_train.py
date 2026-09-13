from pathlib import Path
import torch
from torch.optim import AdamW
from torchmetrics.classification import BinaryAUROC
from nn.layers import value_classifier, deeper_value_classifier
from nn.losses import get_loss
from utils.setseed import set_seed
from ensemble import InSAREnsemble
from ensemble_dataset import build_ensemble_dataloaders
from ensemble_trainer import EnsembleTrainer

DATA_DIR=Path("/content/drive/MyDrive/mining_project/data")
CHECKPOINT_DIR=Path("/content/drive/MyDrive/mining_project/checkpoints")
SPLIT_DIR=DATA_DIR/"dataset_splits"
PAIRING_CSV=DATA_DIR/"ensemble_pairing.csv"
INSAR_CHECKPOINT=CHECKPOINT_DIR/"best_inSAR.pt"
LANDSAT_CHECKPOINT=CHECKPOINT_DIR/"best_Landsat.pt"
ENSEMBLE_CHECKPOINT=CHECKPOINT_DIR/"ensemble_best.pt"
BATCH_SIZE=32; EPOCHS=30; LEARNING_RATE=1e-2

def load_checkpoint(model,path,device):
    path=Path(path)
    if not path.exists(): raise FileNotFoundError(f"Checkpoint not found: {path}. Set the checkpoint path in ensemble_train.py.")
    c=torch.load(path,map_location=device,weights_only=False)
    state=c.get("model_state",c.get("state_dict",c)) if isinstance(c,dict) else c
    state={k.removeprefix("module."):v for k,v in state.items()}
    model.load_state_dict(state,strict=True); return model

def main():
    set_seed(42); device=torch.device("cuda" if torch.cuda.is_available() else "cpu"); print("Device:",device)
    insar=load_checkpoint(value_classifier(),INSAR_CHECKPOINT,device)
    landsat=load_checkpoint(deeper_value_classifier(),LANDSAT_CHECKPOINT,device)
    train_loader,val_loader,test_loader=build_ensemble_dataloaders(SPLIT_DIR,PAIRING_CSV,BATCH_SIZE)
    model=InSAREnsemble(insar,landsat,0.5,True,True)
    trainable=[p for p in model.parameters() if p.requires_grad]
    if len(trainable)!=1: raise RuntimeError("Stage-1 ensemble should have exactly one trainable parameter")
    opt=AdamW(trainable,lr=LEARNING_RATE,weight_decay=0.0)
    trainer=EnsembleTrainer(model,opt,get_loss("bce"),train_loader,val_loader,device,BinaryAUROC().to(device),torch.optim.lr_scheduler.ReduceLROnPlateau(opt,patience=3,mode="max",factor=0.3))
    best=trainer.fit(EPOCHS); print("Best validation AUC:",best); print("InSAR weight:",model.get_insar_weight().item()); trainer.save(ENSEMBLE_CHECKPOINT)
    auc,_,_=trainer.test(test_loader); print(f"Final ensemble test AUC: {auc:.4f}")
if __name__=="__main__": main()
