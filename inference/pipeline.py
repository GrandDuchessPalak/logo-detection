import io
import requests
import torch
from PIL import Image
from concurrent.futures import ThreadPoolExecutor, as_completed


def fetch_image(url, timeout=2):
    try:
        resp = requests.get(url, timeout=timeout)
        if resp.status_code == 200:
            return Image.open(io.BytesIO(resp.content)).convert("RGB")
    except Exception:
        return None
    return None


class InferencePipeline:
    def __init__(self, model, transform, device=None, num_workers=16, timeout=2):
        self.model = model
        self.transform = transform
        self.device = device or ("cuda" if torch.cuda.is_available() else "cpu")
        self.model.to(self.device).eval()
        self.num_workers = num_workers
        self.timeout = timeout

    def _fetch_batch(self, urls):
        results = {}
        with ThreadPoolExecutor(max_workers=self.num_workers) as ex:
            futures = {ex.submit(fetch_image, u, self.timeout): u for u in urls}
            for f in as_completed(futures):
                url = futures[f]
                results[url] = f.result()
        return results

    @torch.no_grad()
    def predict(self, url):
        image = fetch_image(url, self.timeout)
        if image is None:
            return None
        tensor = self.transform(image).unsqueeze(0).to(self.device)
        pred_cls, pred_bbox = self.model(tensor)
        return {
            "confidence_score": pred_cls.item(),
            "logo_detected": pred_cls.item() >= 0.5,
            "bounding_box": pred_bbox.squeeze(0).cpu().tolist(),
        }

    def predict_batch(self, urls):
        images = self._fetch_batch(urls)
        out = []
        for url in urls:
            image = images.get(url)
            if image is None:
                out.append(None)
                continue
            tensor = self.transform(image).unsqueeze(0).to(self.device)
            with torch.no_grad():
                pred_cls, pred_bbox = self.model(tensor)
            out.append({
                "confidence_score": pred_cls.item(),
                "logo_detected": pred_cls.item() >= 0.5,
                "bounding_box": pred_bbox.squeeze(0).cpu().tolist(),
            })
        return out
