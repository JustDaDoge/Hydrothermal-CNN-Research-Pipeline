from pathlib import Path
import torch
from tqdm.auto import tqdm

class EnsembleTrainer:
    def __init__(self, model, optimizer, criterion, train_loader, val_loader, device, metric, scheduler=None):
        self.model=model.to(device); self.optimizer=optimizer; self.criterion=criterion; self.train_loader=train_loader; self.val_loader=val_loader; self.device=device; self.metric=metric; self.scheduler=scheduler
        self.train_losses=[]; self.val_losses=[]; self.val_aucs=[]
    def _move(self,b):
        x1,x2,y=b[:3]; return x1.to(self.device),x2.to(self.device),y.float().view(-1,1).to(self.device)
    def train_one_epoch(self):
        self.model.train(); self.model.insar_model.eval(); self.model.landsat_model.eval(); total_loss=total=0
        for b in tqdm(self.train_loader,desc="Ensemble training"):
            x1,x2,y=self._move(b); self.optimizer.zero_grad(set_to_none=True); z=self.model(x1,x2); loss=self.criterion(z,y); loss.backward(); self.optimizer.step(); total_loss+=loss.item()*y.size(0); total+=y.size(0)
        return total_loss/total
    @torch.no_grad()
    def validate(self):
        self.model.eval(); self.model.insar_model.eval(); self.model.landsat_model.eval(); ps=[]; ys=[]; total_loss=total=0
        for b in tqdm(self.val_loader,desc="Ensemble validation"):
            x1,x2,y=self._move(b); z=self.model(x1,x2); loss=self.criterion(z,y); ps.append(torch.sigmoid(z)); ys.append(y); total_loss+=loss.item()*y.size(0); total+=y.size(0)
        auc=float(self.metric(torch.cat(ps),torch.cat(ys)).detach().cpu()); return total_loss/total,auc
    def fit(self,epochs=30):
        best_auc=-float("inf"); best_state=None
        for e in range(epochs):
            tl=self.train_one_epoch(); vl,va=self.validate(); self.train_losses.append(tl); self.val_losses.append(vl); self.val_aucs.append(va)
            if self.scheduler is not None: self.scheduler.step(va)
            if va>best_auc: best_auc=va; best_state={k:v.detach().cpu().clone() for k,v in self.model.state_dict().items()}
            w=self.model.get_insar_weight().item(); print(f"Epoch {e+1:03d} | train loss={tl:.4f} | val loss={vl:.4f} | val AUC={va:.4f} | InSAR={w:.4f} | Landsat={1-w:.4f}")
        if best_state is not None: self.model.load_state_dict(best_state)
        return best_auc
    @torch.no_grad()
    def test(self,test_loader):
        self.model.eval(); self.model.insar_model.eval(); self.model.landsat_model.eval(); ps=[]; ys=[]
        for b in tqdm(test_loader,desc="Ensemble test"):
            x1,x2,y=self._move(b); ps.append(torch.sigmoid(self.model(x1,x2))); ys.append(y)
        p,y=torch.cat(ps),torch.cat(ys); return float(self.metric(p,y).detach().cpu()),p.cpu(),y.cpu()
    def save(self,path):
        path=Path(path); path.parent.mkdir(parents=True,exist_ok=True); w=self.model.get_insar_weight().item(); torch.save({"model_state":self.model.state_dict(),"train_losses":self.train_losses,"val_losses":self.val_losses,"val_aucs":self.val_aucs,"insar_weight":w,"landsat_weight":1-w},path)
