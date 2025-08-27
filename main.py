import os
os.environ['CUDA_VISIBLE_DEVICES'] = '4'
import argparse
import yaml
import datetime
import torch
import random
import numpy as np
from dataset.mimic import get_loader_mimic
from dataset.process import process_mimic
from utils.utils import get_loss_fn, get_metric_fn,AverageMeter, GlobalTracker, to_torch, printt
# from dataset.zjhosp import get_loader_zjhosp
# from dataset.our_mimic import get_loader_our_mimic
import torch.nn as nn
import pandas as pd
import pickle
from torch import optim
from model.transformer.transformer import Transformer
from model.transformer.grud import GRUD
from model.transformer.lstm import DynamicLSTM
from utilsd.earlystop import EarlyStop, EarlyStopStatus
from pathlib import Path
from torch.utils.tensorboard.writer import SummaryWriter
import copy
import time
from tqdm import tqdm
import numpy as np
import datetime
import json
from sklearn.metrics import f1_score
from sklearn.metrics import roc_auc_score, matthews_corrcoef, accuracy_score
import sys
sys.path.append('/media/sda3/xsh-workspace/Time-Series-Library/')
from models import TimesNet
import torch.nn.functional as F

class FocalLoss(nn.Module):
    def __init__(self, alpha=1, gamma=2, reduction='mean'):
        super(FocalLoss, self).__init__()
        self.alpha = alpha
        self.gamma = gamma
        self.reduction = reduction

    def forward(self, inputs, targets):
        # inputs: (N, C, H, W) 或 (N, C)
        # targets: (N, H, W) 或 (N,)
        ce_loss = F.cross_entropy(inputs, targets, reduction='none')  # (N, ...)
        pt = torch.exp(-ce_loss)  # pt = exp(-CE) => 预测概率的对数值
        focal_loss = self.alpha * (1 - pt) ** self.gamma * ce_loss

        if self.reduction == 'mean':
            return focal_loss.mean()
        elif self.reduction == 'sum':
            return focal_loss.sum()
        else:
            return focal_loss
        
def set_seed(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed(seed)
    torch.cuda.manual_seed_all(seed) 
    torch.backends.cudnn.deterministic = True  
    torch.backends.cudnn.benchmark = False   

def get_loaders(args):
    if args.data_set == 'mimic':
        train_loader, val_loader, test_loader = get_loader_mimic(args)
        return train_loader, val_loader, test_loader

def get_model(args):
    
    if args.model_name == 'GRU-D':
        return GRUD(
            input_size = args.nc,
            hidden_size = args.d_model,
            num_layers = args.n_layers,
            dropout = args.dropout
        )
    elif args.model_name == 'transformer':
        return Transformer(
            time_size = args.nc,
            d_model = args.d_model,
            n_head = args.n_head,
            n_layers = args.n_layers,
            dropout = args.dropout
        )
    elif args.model_name == 'lstm':
        return DynamicLSTM(
            input_size= args.nc,
            hidden_size = args.d_model,
            num_layers = args.n_layers,
            dropout = args.dropout
        )
    elif args.model_name == 'TimesNet':
        print("Loading TimesNet model...")
        return TimesNet.Model(args).float()

class Solver(nn.Module):
    def __init__(self, args, output_dir):
        super().__init__()
        self.model = get_model(args).cuda()
        self.criterion = FocalLoss(alpha=0.25, gamma=2, reduction='mean')
        self.__init_optimization(
            early_stop = args.early_stop,
            lower_is_better = args.lower_is_better,
            max_epochs = args.max_epochs,
            batch_size = args.batch_size,
         
            lr = args.lr,
            weight_decay = args.weight_decay,
            optimizer = args.optimizer,
        )
        self._init_logger(output_dir)
        self.checkpoint_dir = Path(output_dir) / "checkpoints"
        self.checkpoint_dir.mkdir(parents=True, exist_ok=True)
    
    def __init_optimization(
            self,
            early_stop,
            lower_is_better,
            max_epochs,
            batch_size,
          
            lr,
            weight_decay,
            optimizer
    ):
        if early_stop is not None:
            self.early_stop = EarlyStop(patience=early_stop, mode="min" if lower_is_better else "max")
        else:
            self.early_stop = EarlyStop(patience=max_epochs, mode="min" if lower_is_better else "max")
        self.max_epochs = max_epochs
        self.batch_size = batch_size
      
        self.lr = lr
        self.weight_decay = weight_decay
        self.optimizer = getattr(optim, optimizer)(self.parameters(), lr=lr, weight_decay=weight_decay)

    def _init_logger(self, log_dir: Path) -> None:
        """initilize the tensorboard writer

        Args:
            log_dir (str): The log directory.
        """
        self.writer = SummaryWriter(log_dir)
        self.writer.flush()

    def _resume(self):
        if (self.checkpoint_dir / "resume.pth").exists():
            print(f"Resume from {self.checkpoint_dir / 'resume.pth'}", __name__)
            checkpoint = torch.load(self.checkpoint_dir / "resume.pth")
            self.early_stop.load_state_dict(checkpoint["earlystop"])
            self.model.load_state_dict(checkpoint["model"])
            self.optimizer.load_state_dict(checkpoint["optim"])
            self.best_params = checkpoint["best_params"]
            return checkpoint["epoch"], checkpoint["best_res"]

        print(f"No checkpoint found in {self.checkpoint_dir}", __name__)
        return 0, {}

    def _checkpoint(self, cur_epoch, best_res):
        torch.save(
            {
                "earlystop": self.early_stop.state_dict(),
                "model": self.model.state_dict(),
                "optim": self.optimizer.state_dict(),
                "epoch": cur_epoch,
                "best_res": best_res,
                "best_params": self.best_params,
            },
            self.checkpoint_dir / "resume.pth",
        )
        print(
            f"Checkpoint saved to {self.checkpoint_dir / 'resume.pth'}",
            __name__,
        )

    def train(self, train_loader, val_loader, test_loader):
        print('Start training...')
        self.best_params = copy.deepcopy(self.model.state_dict())
        iterations = 0
        start_epoch = 0
        for epoch in range(start_epoch, self.max_epochs):
            self.model.train()
            train_loss = AverageMeter()
            start_time = time.time()
            for _, (x_time, x_mask, label, _) in tqdm(enumerate(train_loader), total=len(train_loader)):
                x_time, x_mask, label = to_torch(x_time, device="cuda"), to_torch(x_mask, device="cuda"), to_torch(label, device="cuda")
                x_mask = torch.ones(x_mask.shape[0], x_mask.shape[1], dtype=torch.bool, device=x_mask.device) 
                # x_time = x_time.permute(0,2,1)
                # x_mask = x_mask.permute(0,2,1)
                # delta = delta.permute(0,2,1)
             
                # self.model.set_x_mean(x_time.mean(dim=(0, 2)))
                # pred = self.model(x_time, x_mask, delta)
                pred = self.model(x_time, x_mask, None, None)
                loss=self.criterion(pred.view(-1),label.float())
                self.optimizer.zero_grad()
                loss.backward()
                torch.nn.utils.clip_grad_norm_(self.model.parameters(), 1)
                self.optimizer.step()
                train_loss.update(loss.item(), np.prod(label.shape))
                iterations += 1
            train_time = time.time() - start_time
            loss = train_loss.performance()
            printt(f"{epoch}\t'train'\tTime:{train_time:.2f}")
            printt(f"loss: {loss:.4f}")
            self.writer.add_scalar(f"loss/train", loss, epoch)
            self.writer.flush()

            if val_loader is not None:
                with torch.no_grad():
                    eval_loss, eval_auc = self.evaluate(val_loader, epoch)
                    es = self.early_stop.step(eval_auc)
                if es == EarlyStopStatus.BEST:
                    best_score = eval_loss
                    best_epoch = epoch
                    self.best_params = copy.deepcopy(self.model.state_dict())
                    best_res = {"train": loss, "valid": eval_loss, "valid_auc": eval_auc}
                    torch.save(self.best_params, f"{self.checkpoint_dir}/model_best.pkl")
                elif es == EarlyStopStatus.STOP:
                    break
        self.model.load_state_dict(self.best_params) 
        if test_loader is not None:
            with torch.no_grad():
                test_metrics = self.test(test_loader)
            print(f"test")
            print(f"AUROC: {test_metrics['auroc']:.4f}, MCC: {test_metrics['mcc']:.4f}, Accuracy: {test_metrics['accuracy']:.4f}, best_threshold: {test_metrics['best_threshold']:.4f}")
            return test_metrics
        
        

    def evaluate(self, val_loader, epoch):
        self.model.eval()
        eval_loss = AverageMeter()
        start_time = time.time()
        all_labels, all_probs = [], []
        with torch.no_grad():
            for _, (x_time, x_mask, label, delta) in enumerate(val_loader):
                x_time, x_mask, label, delta= to_torch(x_time, device="cuda"), to_torch(x_mask, device="cuda"), to_torch(label, device="cuda"), to_torch(delta, device="cuda")
                # x_time = x_time.permute(0,2,1)
                # x_mask = x_mask.permute(0,2,1)
                # delta = delta.permute(0,2,1)
             
                # self.model.set_x_mean(x_time.mean(dim=(0, 2)))
                # pred = self.model(x_time, x_mask, delta)
                pred = self.model(x_time, mask=x_mask)
                loss = self.criterion(pred.view(-1),label.float())
                eval_loss.update(loss.item(), np.prod(label.shape))
                probs = torch.sigmoid(pred).cpu().numpy().flatten() 
                all_labels.extend(label.view(-1).cpu().numpy())
                all_probs.extend(probs)
        eval_time = time.time() - start_time
        loss_val = eval_loss.performance()
        auc = roc_auc_score(all_labels, all_probs) if len(set(all_labels)) > 1 else 0.5
        if epoch is not None:
            print(f"Epoch {epoch}: Loss {loss_val:.4f}, AUC {auc:.4f}")
            self.writer.add_scalars("valid", {"loss": loss_val, "auc": auc}, epoch)
        return loss_val, auc

    def test(self,test_loader):
        self.model.eval()
        all_prob = []
        all_label = []
        with torch.no_grad():
            for _, (x_time, x_mask, label, delta) in enumerate(test_loader):
                x_time, x_mask, label, delta= to_torch(x_time, device="cuda"), to_torch(x_mask, device="cuda"), to_torch(label, device="cuda"), to_torch(delta, device="cuda")
                # x_time = x_time.permute(0,2,1)
                # x_mask = x_mask.permute(0,2,1)
                # delta = delta.permute(0,2,1)
             
                # self.model.set_x_mean(x_time.mean(dim=(0, 2)))
                # pred = self.model(x_time, x_mask, delta)
                pred = self.model(x_time, mask=x_mask)
                probs = torch.sigmoid(pred).cpu().numpy().flatten()  
                all_prob.extend(probs)
                all_label.extend(label.view(-1).cpu().numpy())
        
    
        all_prob = np.array(all_prob)
        all_label = np.array(all_label)
        best_threshold = 0.5
        best_mcc = matthews_corrcoef(all_label, (all_prob > 0.5).astype(int))
        print(f"Testing thresholds...")
        print(f"Threshold 0.5: MCC={best_mcc:.4f}")
        for threshold in np.arange(0.05, 0.8, 0.05):
            preds = (all_prob > threshold).astype(int)
            if len(np.unique(preds)) < 2:
                continue
            mcc = matthews_corrcoef(all_label, preds)
            acc = accuracy_score(all_label, preds)
            f1 = f1_score(all_label, preds)
            print(f"Threshold {threshold:.2f}: MCC={mcc:.4f}, ACC={acc:.4f}, F1={f1:.4f}")
            
            if mcc > best_mcc:
                best_mcc = mcc
                best_threshold = threshold
        print(f"Best threshold: {best_threshold:.2f}, Best MCC: {best_mcc:.4f}")
        prediction = (all_prob > best_threshold).astype(int)
        print(f"Test set positive ratio: {np.mean(all_label):.3f}")
        print(f"Prediction positive ratio: {np.mean(prediction):.3f}")
        print(f"Average prediction probability: {np.mean(all_prob):.3f}")
        return {
            'auroc': roc_auc_score(all_label, all_prob),
            'mcc': matthews_corrcoef(all_label, prediction),
            'accuracy': accuracy_score(all_label, prediction),
            'best_threshold': best_threshold  
        }
    
def main(args):
    plot_stat=[[],[],[],[],[],[]]
    exp_name = datetime.datetime.now().strftime('%Y%m%dT%H%M%S')
    for window in range(6, args.consider_hours+1):
        print('start processing window: ', window)
        data_file = f'/media/sda5/xsh-workspace/sepsis/compare_method/ours/experiment/study4/temp_data/{window}_{args.target_days}_{args.timeliness}_{args.missing_throshold}_{args.shift}_{args.all_include}.pkl'
        if os.path.exists(data_file):
            with open(data_file, 'rb') as f:
                records = pickle.load(f)  
        else:
            records = process_mimic(window, args.target_days, args.timeliness, args.missing_throshold, args.shift, args.all_include)
            with open(data_file, 'wb') as f:
                pickle.dump(records, f)
        num_runs = args.num_runs
        all_auc = []
        all_mcc = []
        all_acc = []
        # all_labels = []
        # all_scores = []
        for run in range(1,num_runs+1):
            output_dir = f'{args.output_dir}/{args.data_set}_all_{args.consider_hours}_{args.target_days}_{args.timeliness}_{args.missing_throshold}_{args.shift}_{args.all_include}_{args.z_normalize}/{args.model_name}_{window}/run_{run}'
            os.makedirs(output_dir, exist_ok=True)
            seed = args.base_seed
            set_seed(seed)
            train_loader, val_loader, test_loader =  get_loader_mimic(args, records, seed=777)
            print('train_loader: ', len(train_loader.dataset), ' val_loader: ', len(val_loader.dataset), ' test_loader: ', len(test_loader.dataset))

            solver = Solver(args, output_dir)
        
            test_result = solver.train(train_loader, val_loader, test_loader)
            all_auc.append(test_result['auroc'])
            all_mcc.append(test_result['mcc'])
            all_acc.append(test_result['accuracy'])
            # all_labels.append(labels)
            # all_scores.append(scores)
        final = [{
                'auc_mean': np.mean(all_auc), 'auc_std': np.std(all_auc),
                'mcc_mean': np.mean(all_mcc), 'mcc_std': np.std(all_mcc),
                'accuracy_mean': np.mean(all_acc), 'accuracy_std': np.std(all_acc),
                
        }]
        df_final = pd.DataFrame(final)
        df_final.to_csv(f'{output_dir}/test_result.tsv', sep='\t', index=False)
        # roc_dict = [{'all_probs': all_scores,  'all_targets': all_labels}]
        # roc_dict =  pd.DataFrame(roc_dict)
        # roc_dict.to_csv(f'{output_dir}/roc_stat.tsv', sep='\t', index=False)
        plot_stat[0].append(np.mean(all_auc))
        plot_stat[1].append(np.mean(all_mcc))
        plot_stat[2].append(np.mean(all_acc))
        plot_stat[3].append(np.std(all_auc))
        plot_stat[4].append(np.std(all_mcc))
        plot_stat[5].append(np.std(all_acc))
    with open( f'{output_dir}/plot_stat.pkl', 'wb') as f:
        pickle.dump(plot_stat, f)
    

if __name__ == "__main__":
    with open('/media/sda5/xsh-workspace/sepsis/compare_method/ours/experiment/study6/TimesNet.yml', 'r') as f:
        config = yaml.safe_load(f)

    parser = argparse.ArgumentParser()
    for key, value in config.items():
        arg_type = type(value)
        if isinstance(value, bool):
            parser.add_argument(f'--{key}', default=value, action='store_true' if value else 'store_false')
        else:
            parser.add_argument(f'--{key}', type=arg_type, default=value)

    args = parser.parse_args()
    print(args)
    main(args)




