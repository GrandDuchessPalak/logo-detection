import os
import torch
from torch.utils.data import DataLoader

from .loss import LogoLoss
from .metrics import accuracy, iou


class Trainer:
    def __init__(self, model, dataset, cfg, device=None):
        self.model = model
        self.dataset = dataset
        self.cfg = cfg
        self.device = device or ("cuda" if torch.cuda.is_available() else "cpu")
        self.model.to(self.device)

        self.criterion = LogoLoss()
        self.optimizer = torch.optim.Adam(model.parameters(), lr=cfg["train"]["lr"])
        os.makedirs(cfg["train"]["checkpoint_dir"], exist_ok=True)

    def train(self):
        batch_size = self.cfg["train"]["batch_size"]
        epochs = self.cfg["train"]["epochs"]
        save_every = self.cfg["train"]["save_every"]

        for epoch in range(1, epochs + 1):
            loader = DataLoader(self.dataset, batch_size=batch_size)
            self.model.train()
            running_loss, running_acc, running_iou, n = 0.0, 0.0, 0.0, 0

            for images, labels, bboxes in loader:
                images, labels, bboxes = images.to(self.device), labels.to(self.device), bboxes.to(self.device)

                self.optimizer.zero_grad()
                pred_cls, pred_bbox = self.model(images)
                loss, _, _ = self.criterion(pred_cls, pred_bbox, labels, bboxes)
                loss.backward()
                self.optimizer.step()

                running_loss += loss.item()
                running_acc += accuracy(pred_cls, labels)
                running_iou += iou(pred_bbox, bboxes)
                n += 1

            print(f"Epoch {epoch}/{epochs} | loss={running_loss/max(n,1):.4f} "
                  f"acc={running_acc/max(n,1):.4f} iou={running_iou/max(n,1):.4f}")

            if epoch % save_every == 0 or epoch == epochs:
                path = os.path.join(self.cfg["train"]["checkpoint_dir"], f"logo_detector_epoch{epoch}.pt")
                torch.save(self.model.state_dict(), path)
                print(f"Saved checkpoint: {path}")
